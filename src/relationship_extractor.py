"""
Spatial relationship extractor for P&ID instrument index generation.

Reads OCR JSON files (preserving all bounding-box coordinates) and the
reconstructed tag list, then for every instrument tag searches the
surrounding spatial neighbourhood for associated engineering objects:

  * **Line numbers**  — e.g. ``20"-LFG-9853``
  * **Equipment IDs** — e.g. ``V-0701``, ``E-1204``, ``T-0804``
  * **Service names** — e.g. ``LEAN FUEL GAS``, ``PROCESS WATER``

Results are assembled into a structured instrument index and exported as
JSON, Excel, a human-readable relationship debug report, a confidence
report, and OpenCV visual validation overlays.

Coordinate contract
-------------------
Every ``IndexedElement`` retains the original OCR bounding-box and the
pre-computed centre coordinates through all phases.  No coordinate
information is ever discarded.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, TypedDict

import cv2
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

from src.config import (
    HIGH_CONFIDENCE,
    INSTRUMENT_INDEX_DIR,
    INSTRUMENT_TYPE_MAP,
    LOG_DIR,
    LOG_FILE,
    MEDIUM_CONFIDENCE,
    OCR_OUTPUT_DIR,
    PROCESSED_DIR,
    SEARCH_RADIUS,
    TAG_OUTPUT_DIR,
    VISUAL_VALIDATION_DIR,
)


# ── Public export type ────────────────────────────────────────────────────────

class InstrumentRecord(TypedDict):
    tag: str
    instrument_type: str
    line_number: str
    equipment: str
    service: str
    confidence: float
    page: str


# ── Internal data structures ──────────────────────────────────────────────────

@dataclass
class IndexedElement:
    """
    Single OCR detection record with all coordinate information preserved.

    All fields map directly to the source ``*_ocr.json`` entry; no
    coordinate data is discarded at any stage of processing.
    """
    text: str
    confidence: float
    bbox: list[list[int]]   # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    center_x: float
    center_y: float
    page: str
    index: int
    element_type: str = "other"   # "line_number" | "equipment" | "service" | "tag" | "other"


@dataclass
class _DebugEntry:
    tag: str
    nearby: list[tuple[str, str, float]]   # (text, type, distance)
    selected_line: str
    selected_equip: str
    selected_service: str


@dataclass
class _VisualEntry:
    tag: str
    page: str
    tag_bbox: list[list[int]]
    related: list[tuple[list[list[int]], str]]   # (bbox, label)


# ── Module-level helpers ──────────────────────────────────────────────────────

# Line number: diameter + service class + numeric ID
# Examples: 20"-LFG-9853  |  12"-FG-1001  |  6"-PW-2004  |  28°-VG-11315
_LINE_RE = re.compile(
    r'\d{1,4}["°\'°]'   # diameter (6", 20°, 3/4')
    r'[\-–—]+'      # separator
    r'[A-Z]{2,6}'             # service class
    r'[\-–—]+'      # separator
    r'\d{3,6}',               # number
    re.IGNORECASE,
)

# Equipment tag: single/double letter + separator + 3-5 digit number
_EQUIP_RE = re.compile(r'^[A-Z]{1,2}[\-–—]\d{3,5}$')

# Service name keywords — at least one must appear in a service candidate
_SERVICE_KW: frozenset[str] = frozenset({
    "GAS", "FUEL", "WATER", "OIL", "STEAM", "AIR", "NITROGEN",
    "LEAN", "RICH", "FLASH", "PROCESS", "COOLING", "HEATING",
    "CONDENSATE", "GLYCOL", "AMINE", "CRUDE", "NATURAL",
    "PRODUCED", "INJECTION", "FLARE", "VENT", "DRAIN",
    "METHANOL", "INHIBITOR", "CHEMICAL", "LIQUID", "VAPOUR",
})

# Tokens that must never be treated as equipment or service candidates
_NOISE: frozenset[str] = frozenset({
    "AM", "PM", "OF", "AT", "IN", "ON", "BY", "TO", "THE", "AND", "OR",
    "IS", "BE", "AS", "IT", "IF", "NO", "UP", "AN", "FOR", "NOT", "BUT",
    "ARE", "ALL", "HAS", "HAD", "HIS", "HER", "ITS", "OUR", "YOU", "THEY",
    "DATE", "PAGE", "NOTE", "NOTES", "SCALE", "TITLE", "SHEET", "SIZE",
    "REV", "DWG", "DESC", "TYPE", "CODE", "AREA", "PLANT", "SPEC",
})

# Visual colours (BGR for OpenCV)
_COL_TAG   = (0,   0,   220)   # red
_COL_LINE  = (220, 80,  0  )   # blue
_COL_EQUIP = (0,   140, 0  )   # green
_COL_SVC   = (0,   165, 255)   # orange
_COL_LINK  = (140, 140, 140)   # grey


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("pid_extractor")
    if logger.handlers:
        return logger
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        fmt="%(asctime)s  [%(levelname)-8s]  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.setLevel(logging.DEBUG)
    return logger


def _norm(text: str) -> str:
    t = text.strip().upper()
    return re.sub(r"[–—\-]+", "-", t).rstrip(",.)(")


def _bbox_center(bbox: list[list[int]]) -> tuple[float, float]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return sum(xs) / len(xs), sum(ys) / len(ys)


# ── Spatial index ─────────────────────────────────────────────────────────────

class _SpatialGrid:
    """
    Grid-partitioned spatial index for O(1)-amortised radius queries.

    The image coordinate space is divided into square cells of side
    ``cell_size`` pixels.  Each element is stored in exactly one cell
    (its centre's cell).  A radius query checks all cells that could
    contain points within the radius, which is at most
    ``(2·⌈r/c⌉+1)²`` cells — a small constant for typical parameters.
    """

    def __init__(
        self,
        elements: list[IndexedElement],
        cell_size: int = 200,
    ) -> None:
        self._cell = cell_size
        self._grid: dict[tuple[int, int], list[IndexedElement]] = {}
        for e in elements:
            key = self._key(e.center_x, e.center_y)
            self._grid.setdefault(key, []).append(e)

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return int(x) // self._cell, int(y) // self._cell

    def query_radius(
        self, x: float, y: float, radius: float
    ) -> list[tuple[float, IndexedElement]]:
        """
        Return ``(distance, element)`` pairs within ``radius`` pixels,
        sorted ascending by distance.
        """
        span = math.ceil(radius / self._cell) + 1
        cx, cy = self._key(x, y)
        results: list[tuple[float, IndexedElement]] = []

        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for e in self._grid.get((cx + dx, cy + dy), []):
                    d = math.hypot(e.center_x - x, e.center_y - y)
                    if d <= radius:
                        results.append((d, e))

        results.sort(key=lambda t: t[0])
        return results


# ── Main class ────────────────────────────────────────────────────────────────

class RelationshipExtractor:
    """
    Extracts spatial relationships between instrument tags and nearby
    engineering objects to build a structured P&ID instrument index.

    Usage
    -----
    >>> extractor = RelationshipExtractor()
    >>> extractor.process_directory()
    """

    _SEPARATOR = "=" * 49

    def __init__(
        self,
        ocr_dir: Path = OCR_OUTPUT_DIR,
        tag_file: Path = TAG_OUTPUT_DIR / "reconstructed_tags.json",
        output_dir: Path = INSTRUMENT_INDEX_DIR,
        processed_dir: Path = PROCESSED_DIR,
        search_radius: int = SEARCH_RADIUS,
        high_conf: float = HIGH_CONFIDENCE,
        mid_conf: float = MEDIUM_CONFIDENCE,
    ) -> None:
        self.ocr_dir = ocr_dir
        self.tag_file = tag_file
        self.output_dir = output_dir
        self.visual_dir = VISUAL_VALIDATION_DIR
        self.processed_dir = processed_dir
        self.search_radius = search_radius
        self.high_conf = high_conf
        self.mid_conf = mid_conf

        self._log = _get_logger()
        self._start_time: float = 0.0

        # Populated during build_index(); used by generate_visual_validation()
        self._visual_entries: list[_VisualEntry] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def process_directory(self) -> None:
        """
        Run the full relationship extraction pipeline.

        Steps: load OCR → load tags → classify elements → build spatial
        indices → find relationships → export JSON / Excel / reports /
        visual overlays.

        When OpenAI direct extraction is available (direct_extraction.json),
        the spatial pipeline is bypassed and results are used directly.
        """
        self._print_header()
        self._start_time = time.perf_counter()

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.visual_dir.mkdir(parents=True, exist_ok=True)

        # ── Fast path: use OpenAI direct extraction when available ────────────
        direct_file = self.ocr_dir / "direct_extraction.json"
        if direct_file.exists():
            records = self._build_from_direct_extraction(direct_file)
            if records:
                print(f"\nDirect extraction available — {len(records)} instruments")
                print("(skipping spatial reconstruction)")
                self.export_json(records)
                self.export_excel(records)
                self.generate_confidence_report(records)
                self.print_summary(records)
                return

        # ── Spatial pipeline fallback ─────────────────────────────────────────
        pages = self.load_ocr_data()
        if not pages:
            print("\n✗ No OCR JSON files found.")
            return

        tags = self.load_tags()
        if not tags:
            print("\n✗ No reconstructed tags found.")
            return

        print(f"\nOCR Pages Loaded : {len(pages)}")
        print(f"Tags to Process  : {len(tags)}")

        records, debug_entries = self.build_index(pages, tags)

        print(f"\nIndex Records    : {len(records)}")

        self.export_json(records)
        self.export_excel(records)
        self.generate_debug_report(debug_entries)
        self.generate_confidence_report(records)
        self.generate_visual_validation(pages)

        print("\nFiles Generated:")
        print("  ✓ instrument_index.json")
        print("  ✓ instrument_index.xlsx")
        print("  ✓ relationship_debug.txt")
        print("  ✓ confidence_report.json")
        print("  ✓ visual_validation/  (see folder)")

        self.print_summary(records)

    def load_ocr_data(self) -> dict[str, list[IndexedElement]]:
        """
        Load every ``*_ocr.json`` from ``ocr_dir``.

        Returns
        -------
        dict[str, list[IndexedElement]]
            Mapping of page stem (e.g. ``"page_1"``) to element list.
            All bounding-box and coordinate data is preserved verbatim.
        """
        if not self.ocr_dir.exists():
            self._log.error("OCR directory missing: %s", self.ocr_dir)
            return {}

        pages: dict[str, list[IndexedElement]] = {}

        for path in sorted(self.ocr_dir.glob("*_ocr.json")):
            page_stem = path.stem.replace("_ocr", "")   # "page_1"
            try:
                raw: list[dict] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self._log.warning("Cannot load %s: %s", path.name, exc)
                continue

            elements: list[IndexedElement] = []
            for idx, item in enumerate(raw):
                text = item.get("text", "").strip()
                if not text:
                    continue
                bbox: list[list[int]] = item.get("bbox", [[0, 0]] * 4)
                cx, cy = _bbox_center(bbox)
                elements.append(
                    IndexedElement(
                        text=text,
                        confidence=float(item.get("confidence", 0.0)),
                        bbox=bbox,
                        center_x=cx,
                        center_y=cy,
                        page=page_stem,
                        index=idx,
                    )
                )

            # Classify element types in-place
            self._classify_elements(elements)
            pages[page_stem] = elements
            self._log.debug(
                "Loaded %s — %d elements", path.name, len(elements)
            )

        return pages

    def load_tags(self) -> list[dict]:
        """
        Load ``reconstructed_tags.json``.

        Returns
        -------
        list[dict]
            Each dict has ``tag``, ``prefix``, ``number``,
            ``combined_confidence``, ``occurrences``.
        """
        if not self.tag_file.exists():
            self._log.error("Tag file not found: %s", self.tag_file)
            return []
        try:
            return json.loads(self.tag_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self._log.error("Cannot load tags: %s", exc)
            return []

    def build_spatial_index(
        self, elements: list[IndexedElement]
    ) -> _SpatialGrid:
        """Build a grid-based spatial index over ``elements``."""
        return _SpatialGrid(elements)

    def find_line_numbers(
        self, elements: list[IndexedElement]
    ) -> list[IndexedElement]:
        """Return elements classified as line numbers."""
        return [e for e in elements if e.element_type == "line_number"]

    def find_equipment(
        self, elements: list[IndexedElement]
    ) -> list[IndexedElement]:
        """Return elements classified as equipment IDs."""
        return [e for e in elements if e.element_type == "equipment"]

    def find_services(
        self, elements: list[IndexedElement]
    ) -> list[IndexedElement]:
        """Return elements classified as service names."""
        return [e for e in elements if e.element_type == "service"]

    def calculate_distance(
        self, x1: float, y1: float, x2: float, y2: float
    ) -> float:
        """Return Euclidean distance between two points."""
        return math.hypot(x2 - x1, y2 - y1)

    def rank_candidates(
        self,
        tag_elem: IndexedElement,
        nearby: list[tuple[float, IndexedElement]],
    ) -> dict[str, list[tuple[float, IndexedElement]]]:
        """
        Partition and sort ``nearby`` elements by category.

        Returns
        -------
        dict
            Keys: ``"line_number"``, ``"equipment"``, ``"service"``.
            Values: ``(distance, element)`` lists, ascending by distance.
        """
        ranked: dict[str, list[tuple[float, IndexedElement]]] = {
            "line_number": [],
            "equipment": [],
            "service": [],
        }
        for dist, elem in nearby:
            if id(elem) == id(tag_elem):
                continue
            if elem.element_type in ranked:
                ranked[elem.element_type].append((dist, elem))

        return ranked

    def build_index(
        self,
        pages: dict[str, list[IndexedElement]],
        tags: list[dict],
    ) -> tuple[list[InstrumentRecord], list[_DebugEntry]]:
        """
        Build the instrument index by associating each tag with nearby objects.

        For each tag the method:

        1. Searches all pages for the OCR element whose text contains the tag.
        2. Queries the spatial index within ``search_radius`` pixels.
        3. Ranks candidates by distance and picks the closest of each type.
        4. Computes a combined confidence score.
        5. Records visual data for overlay generation.

        Parameters
        ----------
        pages:
            Output of :meth:`load_ocr_data`.
        tags:
            Output of :meth:`load_tags`.

        Returns
        -------
        tuple
            ``(records, debug_entries)``
        """
        # Build one spatial index per page
        spatial: dict[str, _SpatialGrid] = {
            pg: self.build_spatial_index(elems)
            for pg, elems in pages.items()
        }

        records: list[InstrumentRecord] = []
        debug_entries: list[_DebugEntry] = []
        self._visual_entries = []

        for tag_dict in tags:
            tag_str: str = tag_dict["tag"]
            prefix: str = tag_dict["prefix"]
            base_conf: float = tag_dict.get("combined_confidence", 0.5)

            # ── Find the tag's OCR element ─────────────────────────────────
            tag_elem: Optional[IndexedElement] = None
            tag_page: Optional[str] = None

            for pg, elems in pages.items():
                elem = self._find_tag_element(tag_str, elems)
                if elem is not None:
                    tag_elem = elem
                    tag_page = pg
                    break

            if tag_elem is None or tag_page is None:
                # Tag not located in OCR — produce a minimal record
                records.append(
                    InstrumentRecord(
                        tag=tag_str,
                        instrument_type=self._instrument_type(prefix),
                        line_number="",
                        equipment="",
                        service="",
                        confidence=round(base_conf, 4),
                        page="unknown",
                    )
                )
                debug_entries.append(
                    _DebugEntry(tag_str, [], "", "", "")
                )
                continue

            # ── Spatial query ──────────────────────────────────────────────
            nearby = spatial[tag_page].query_radius(
                tag_elem.center_x,
                tag_elem.center_y,
                self.search_radius,
            )
            ranked = self.rank_candidates(tag_elem, nearby)

            # ── Select best candidate per type ─────────────────────────────
            def _best(
                candidates: list[tuple[float, IndexedElement]],
            ) -> tuple[str, float, Optional[list[list[int]]]]:
                if not candidates:
                    return "", 0.0, None
                dist, elem = candidates[0]
                return elem.text, elem.confidence, elem.bbox

            line_text, line_conf, line_bbox = _best(ranked["line_number"])
            equip_text, equip_conf, equip_bbox = _best(ranked["equipment"])
            svc_text, svc_conf, svc_bbox = _best(ranked["service"])

            # ── Confidence scoring ─────────────────────────────────────────
            conf_parts = [base_conf]
            if line_conf:
                conf_parts.append(line_conf)
            if equip_conf:
                conf_parts.append(equip_conf)
            combined = round(sum(conf_parts) / len(conf_parts), 4)

            # ── Assemble record ────────────────────────────────────────────
            records.append(
                InstrumentRecord(
                    tag=tag_str,
                    instrument_type=self._instrument_type(prefix),
                    line_number=line_text,
                    equipment=equip_text,
                    service=svc_text,
                    confidence=combined,
                    page=tag_page,
                )
            )

            # ── Debug entry ────────────────────────────────────────────────
            nearby_items: list[tuple[str, str, float]] = []
            for dist, elem in nearby[:15]:
                if id(elem) == id(tag_elem):
                    continue
                if elem.element_type != "other":
                    nearby_items.append((elem.text, elem.element_type, round(dist, 1)))

            debug_entries.append(
                _DebugEntry(
                    tag=tag_str,
                    nearby=nearby_items,
                    selected_line=line_text,
                    selected_equip=equip_text,
                    selected_service=svc_text,
                )
            )

            # ── Visual entry ───────────────────────────────────────────────
            related: list[tuple[list[list[int]], str]] = []
            if line_bbox:
                related.append((line_bbox, f"LINE: {line_text}"))
            if equip_bbox:
                related.append((equip_bbox, f"EQUIP: {equip_text}"))
            if svc_bbox:
                related.append((svc_bbox, f"SVC: {svc_text}"))

            self._visual_entries.append(
                _VisualEntry(
                    tag=tag_str,
                    page=tag_page,
                    tag_bbox=tag_elem.bbox,
                    related=related,
                )
            )

        self._log.info(
            "Index built — %d records from %d tags", len(records), len(tags)
        )
        return records, debug_entries

    def export_json(self, records: list[InstrumentRecord]) -> None:
        """Write ``instrument_index.json`` to ``output_dir``."""
        out = self.output_dir / "instrument_index.json"
        try:
            out.write_text(
                json.dumps(records, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log.info("JSON exported: %s", out.name)
        except OSError as exc:
            self._log.error("JSON write failed: %s", exc)
            raise

    def export_excel(self, records: list[InstrumentRecord]) -> None:
        """
        Write ``instrument_index.xlsx`` to ``output_dir``.

        Columns: Tag | Instrument Type | Line Number | Equipment | Service |
        Confidence.  Header row is bold white on dark navy.
        """
        out = self.output_dir / "instrument_index.xlsx"

        df = pd.DataFrame(
            [
                {
                    "Tag":             r["tag"],
                    "Instrument Type": r["instrument_type"],
                    "Line Number":     r["line_number"],
                    "Equipment":       r["equipment"],
                    "Service":         r["service"],
                    "Confidence":      r["confidence"],
                }
                for r in records
            ]
        )

        try:
            with pd.ExcelWriter(out, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="Instrument Index")
                ws = writer.sheets["Instrument Index"]

                hdr_font = Font(bold=True, color="FFFFFF")
                hdr_fill = PatternFill(fill_type="solid", fgColor="1F3864")
                center = Alignment(horizontal="center")

                for cell in ws[1]:
                    cell.font = hdr_font
                    cell.fill = hdr_fill
                    cell.alignment = center

                for col, width in zip("ABCDEF", [14, 34, 22, 12, 24, 12]):
                    ws.column_dimensions[col].width = width

            self._log.info("Excel exported: %s  (%d rows)", out.name, len(df))
        except Exception as exc:  # noqa: BLE001
            self._log.error("Excel write failed: %s", exc)
            raise

    def generate_debug_report(self, entries: list[_DebugEntry]) -> None:
        """
        Write ``relationship_debug.txt`` — one section per tag showing
        all nearby objects found and the final selections.
        """
        lines: list[str] = []
        lines.append("=" * 56)
        lines.append("P&ID SPATIAL RELATIONSHIP DEBUG REPORT")
        lines.append("=" * 56)

        for entry in entries:
            lines.append(f"\n\n{'─'*40}")
            lines.append(entry.tag)
            lines.append(f"{'─'*40}")

            if entry.nearby:
                lines.append("\nNearby Objects:")
                for text, etype, dist in entry.nearby:
                    lines.append(f"  [{etype:11s}]  {text!r:<35}  Distance: {dist:.0f}px")
            else:
                lines.append("\nNearby Objects: (none within search radius)")

            lines.append("\nSelected:")
            lines.append(f"  Line Number → {entry.selected_line or '(not found)'}")
            lines.append(f"  Equipment   → {entry.selected_equip or '(not found)'}")
            lines.append(f"  Service     → {entry.selected_service or '(not found)'}")

        out = self.output_dir / "relationship_debug.txt"
        try:
            out.write_text("\n".join(lines), encoding="utf-8")
            self._log.info("Debug report written: %s", out.name)
        except OSError as exc:
            self._log.error("Debug report write failed: %s", exc)

    def generate_confidence_report(self, records: list[InstrumentRecord]) -> None:
        """
        Write ``confidence_report.json`` bucketing records by confidence tier.
        """
        high = sum(1 for r in records if r["confidence"] >= self.high_conf)
        mid  = sum(1 for r in records if self.mid_conf <= r["confidence"] < self.high_conf)
        low  = sum(1 for r in records if r["confidence"] < self.mid_conf)

        report = {
            "total_tags":        len(records),
            "high_confidence":   high,
            "medium_confidence": mid,
            "low_confidence":    low,
            "thresholds": {
                "high":   self.high_conf,
                "medium": self.mid_conf,
            },
        }
        out = self.output_dir / "confidence_report.json"
        try:
            out.write_text(
                json.dumps(report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log.info("Confidence report written: %s", out.name)
        except OSError as exc:
            self._log.error("Confidence report write failed: %s", exc)

    def generate_visual_validation(
        self, pages: dict[str, list[IndexedElement]]
    ) -> None:
        """
        Produce one OpenCV overlay image per page.

        For each instrument tag draws:

        * Red bounding box around the tag element.
        * Colour-coded bounding boxes around related objects
          (blue = line number, green = equipment, orange = service).
        * Grey lines connecting the tag centre to each related object.
        * Text labels above each bounding box.

        Images are saved to ``visual_validation/page_N_relationships.png``
        at 25 % of the processed image size (readable without being huge).
        """
        # Group visual entries by page
        by_page: dict[str, list[_VisualEntry]] = {}
        for ve in self._visual_entries:
            by_page.setdefault(ve.page, []).append(ve)

        for page_stem, entries in by_page.items():
            img_path = self.processed_dir / f"{page_stem}_processed.png"
            if not img_path.exists():
                self._log.warning("Processed image not found: %s", img_path)
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                self._log.warning("Cannot read image: %s", img_path)
                continue

            overlay = img.copy()

            for ve in entries:
                tag_cx = int(sum(p[0] for p in ve.tag_bbox) / len(ve.tag_bbox))
                tag_cy = int(sum(p[1] for p in ve.tag_bbox) / len(ve.tag_bbox))

                # Draw tag bounding box
                self._draw_box(overlay, ve.tag_bbox, _COL_TAG, ve.tag)

                # Draw related objects and connecting lines
                for bbox, label in ve.related:
                    if "LINE" in label:
                        colour = _COL_LINE
                    elif "EQUIP" in label:
                        colour = _COL_EQUIP
                    else:
                        colour = _COL_SVC

                    self._draw_box(overlay, bbox, colour, label)

                    obj_cx = int(sum(p[0] for p in bbox) / len(bbox))
                    obj_cy = int(sum(p[1] for p in bbox) / len(bbox))
                    cv2.line(
                        overlay,
                        (tag_cx, tag_cy),
                        (obj_cx, obj_cy),
                        _COL_LINK,
                        thickness=3,
                        lineType=cv2.LINE_AA,
                    )

            # Scale down to 25% for file size
            h, w = overlay.shape[:2]
            small = cv2.resize(overlay, (w // 4, h // 4), interpolation=cv2.INTER_AREA)

            out_path = self.visual_dir / f"{page_stem}_relationships.png"
            cv2.imwrite(str(out_path), small)
            self._log.info("Visual overlay saved: %s", out_path.name)

    def print_summary(self, records: list[InstrumentRecord]) -> None:
        """Print the final run summary to stdout."""
        elapsed = round(time.perf_counter() - self._start_time, 2)
        matched = sum(
            1 for r in records
            if r["line_number"] or r["equipment"] or r["service"]
        )
        high = sum(1 for r in records if r["confidence"] >= self.high_conf)
        mid  = sum(1 for r in records if self.mid_conf <= r["confidence"] < self.high_conf)
        low  = sum(1 for r in records if r["confidence"] < self.mid_conf)

        print(f"\n{self._SEPARATOR}")
        print("INSTRUMENT INDEX COMPLETED")
        print(self._SEPARATOR)

        print("\n─── Statistics ───────────────────────────────────")
        print(f"  Total Tags         : {len(records)}")
        print(f"  Tags with Context  : {matched}")
        print(f"  High Confidence    : {high}")
        print(f"  Medium Confidence  : {mid}")
        print(f"  Low Confidence     : {low}")
        print(f"  Execution Time     : {elapsed}s")
        print(f"  Output Directory   : {self.output_dir}")
        print("──────────────────────────────────────────────────\n")

        self._log.info(
            "Instrument index complete — %d records  elapsed=%.2fs",
            len(records), elapsed,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _classify_elements(self, elements: list[IndexedElement]) -> None:
        """
        Classify each element's ``element_type`` in-place.

        Priority: line_number → equipment → service → other.
        """
        for elem in elements:
            text_norm = _norm(elem.text)
            words = text_norm.split()

            if not words or text_norm in _NOISE:
                continue

            # Line number check
            if _LINE_RE.search(text_norm):
                elem.element_type = "line_number"
                continue

            # Equipment check: short tag like "V-0701", "E-1204"
            if _EQUIP_RE.match(text_norm):
                elem.element_type = "equipment"
                continue

            # Service check: 1-4 all-alpha words, ≥1 service keyword
            if 1 <= len(words) <= 4:
                all_alpha = all(re.match(r"^[A-Z]+$", w) for w in words)
                has_kw = any(w in _SERVICE_KW for w in words)
                if all_alpha and has_kw:
                    elem.element_type = "service"

    def _find_tag_element(
        self, tag: str, elements: list[IndexedElement]
    ) -> Optional[IndexedElement]:
        """
        Find the OCR element whose normalised text contains ``tag``.

        Tries exact match first, then substring match to handle combined
        elements like ``"P-2416/P-2417"`` or ``"V—0704,"``.
        """
        tag_norm = _norm(tag)
        best: Optional[IndexedElement] = None
        best_conf = -1.0

        for elem in elements:
            elem_norm = _norm(elem.text)
            if tag_norm == elem_norm or tag_norm in elem_norm:
                if elem.confidence > best_conf:
                    best_conf = elem.confidence
                    best = elem

        return best

    def _instrument_type(self, prefix: str) -> str:
        """Return the human-readable instrument type for ``prefix``."""
        return INSTRUMENT_TYPE_MAP.get(prefix.upper(), f"Unknown ({prefix})")

    @staticmethod
    def _draw_box(
        img: np.ndarray,
        bbox: list[list[int]],
        colour: tuple[int, int, int],
        label: str,
    ) -> None:
        """Draw a polygon bounding box and a text label above it."""
        pts = np.array(bbox, dtype=np.int32)
        cv2.polylines(img, [pts], isClosed=True, color=colour, thickness=6)

        x_min = min(p[0] for p in bbox)
        y_min = max(min(p[1] for p in bbox) - 16, 20)
        cv2.putText(
            img,
            label[:40],
            (x_min, y_min),
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1.6,
            color=colour,
            thickness=4,
            lineType=cv2.LINE_AA,
        )

    def _build_from_direct_extraction(self, path: Path) -> list[InstrumentRecord]:
        """
        Build an instrument index directly from OpenAI's extracted instrument table,
        bypassing all spatial reconstruction logic.
        """
        try:
            data: list[dict] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self._log.warning("Cannot load direct extraction: %s", exc)
            return []

        records: list[InstrumentRecord] = []
        for item in data:
            tag = str(item.get("tag", "")).strip()
            if not tag:
                continue
            m = re.match(r"^([A-Za-z]+)", tag)
            prefix = m.group(1).upper() if m else ""
            records.append(
                InstrumentRecord(
                    tag=tag,
                    instrument_type=self._instrument_type(prefix),
                    line_number=str(item.get("line_number", "")).strip(),
                    equipment=str(item.get("equipment_id", "")).strip(),
                    service=str(item.get("service", "")).strip(),
                    confidence=1.0,
                    page=str(item.get("page", "unknown")),
                )
            )

        self._log.info("Direct extraction loaded — %d records", len(records))
        return records

    def _print_header(self) -> None:
        print(f"\n{self._SEPARATOR}")
        print("P&ID SPATIAL RELATIONSHIP EXTRACTION")
        print(self._SEPARATOR)
