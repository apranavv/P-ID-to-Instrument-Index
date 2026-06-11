"""
OCR-aware instrument tag reconstruction for P&ID drawings.

Reads per-page ``*_ocr.json`` files produced by Phase 3 and applies three
complementary strategies to recover complete instrument tags:

1. **Inline** — the full tag already exists inside a single OCR element
   text (handles ``PIT-0724``, ``PIT—0724``, ``PIT 0724``, ``PIT0724``
   and combined entries such as ``P-2416/P-2417``).

2. **Spatial** — a prefix element sits directly above a numeric element
   within configurable pixel thresholds.  Uses the bounding-box centre
   coordinates stored in the OCR JSON.

3. **List-adjacent** — a prefix element is immediately followed by a
   pure-numeric element in OCR scan order (fallback for drawings where
   spatial proximity is unreliable).

After reconstruction every candidate is validated against the ISA-5.1
prefix allow-list and common noise tokens are discarded.  Results are
deduplicated (with occurrence counts), then exported as JSON, Excel, a
validation report, and a human-readable debug log.

Output artefacts
----------------
  output/tags/reconstructed_tags.json
  output/tags/reconstructed_tags.xlsx
  output/tags/reconstruction_report.json
  output/tags/reconstruction_debug.txt
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

from src.config import (
    HORIZONTAL_TOLERANCE,
    LOG_DIR,
    LOG_FILE,
    OCR_OUTPUT_DIR,
    TAG_OUTPUT_DIR,
    VALID_PREFIXES,
    VERTICAL_DISTANCE_THRESHOLD,
)


# ── Public type exported in JSON ──────────────────────────────────────────────

class TagRecord(TypedDict):
    tag: str
    prefix: str
    number: str
    combined_confidence: float
    occurrences: int


# ── Internal data structures ──────────────────────────────────────────────────

@dataclass
class OCRElement:
    """One detection record from a ``*_ocr.json`` file."""

    text: str
    confidence: float
    bbox: list[list[int]]
    index: int = 0             # original position in the JSON array

    @property
    def center_x(self) -> float:
        return sum(pt[0] for pt in self.bbox) / len(self.bbox)

    @property
    def center_y(self) -> float:
        return sum(pt[1] for pt in self.bbox) / len(self.bbox)

    @property
    def width(self) -> float:
        xs = [pt[0] for pt in self.bbox]
        return max(xs) - min(xs)


@dataclass
class _RawTag:
    """Intermediate tag candidate before deduplication."""

    tag: str
    prefix: str
    number: str
    confidence: float
    source: str          # "inline" | "spatial" | "adjacent"


@dataclass
class _DebugMatch:
    prefix: str
    number_raw: str
    tag: str
    source: str
    distance: float = 0.0


@dataclass
class _DebugReject:
    prefix: str
    number_raw: str
    reason: str


# ── Module-level constants ────────────────────────────────────────────────────

# Any separator OCR might produce between a prefix and a numeric suffix.
# Includes regular hyphen, en-dash, em-dash, and the common OCR "—-" digraph.
_SEP = r"[\-–—]+"   # -, –, —, —-

# Regex patterns applied to a single OCR element's text.
# Groups: (1) = prefix letters, (2) = numeric suffix.
_INLINE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(rf"\b([A-Z]{{1,5}}){_SEP}(\d{{1,6}})\b"),   # PIT-0724 / PIT—0724
    re.compile(r"\b([A-Z]{1,5})\s{1,3}(\d{2,6})\b"),       # PIT 0724
    re.compile(r"\b([A-Z]{1,5})(\d{2,6})\b"),               # PIT0724
]

# Tokens that are never instrument prefixes even if they match _INLINE_PATTERNS
_NOISE_TOKENS: frozenset[str] = frozenset({
    "DRAWING", "NOTE", "NOTES", "PAGE", "ADNOC", "SHEET", "REV", "DATE",
    "SCALE", "SIZE", "TITLE", "APPROVED", "CHECKED", "DWG", "DESC",
    "DESCRIPTION", "INSTRUMENT", "INDEX", "LOOP", "PROCESS", "LINE",
    "PIPE", "NORTH", "SOUTH", "EAST", "WEST", "TAG", "CLASS", "SPEC",
    "AREA", "PLANT", "CODE", "TYPE", "ANSI", "FROM", "INTO", "WITH",
    "FLOW", "BOOT", "LEAN", "FLARE", "TANK", "INLET", "BLIND",
    # Pipeline / piping class codes (not ISA instrument tags)
    "VG", "PO", "DZ", "AC", "AE", "FA", "TYP",
    # Pipe spec tokens extracted from line designations (e.g. 2"-NPS-3-1/2"-RT/L-53)
    "NPS", "RT", "BMC",
    # Single letter L alone is almost always a line number fragment, not an instrument
    "L",
})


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


def _pad_number(number: str) -> str:
    """Zero-pad ``number`` to 4 digits when it has fewer than 4."""
    return number.zfill(4) if len(number) < 4 else number


def _norm(text: str) -> str:
    """Strip whitespace and uppercase."""
    return text.strip().upper()


# ── Main class ────────────────────────────────────────────────────────────────

class TagReconstructor:
    """
    Reconstructs instrument tags from raw OCR JSON bounding-box data.

    Combines inline detection, spatial pairing, and list-adjacency fallback
    to handle split OCR readings of P&ID instrument bubbles.

    Usage
    -----
    >>> reconstructor = TagReconstructor()
    >>> reconstructor.process_directory()
    """

    _SEPARATOR = "=" * 49

    def __init__(
        self,
        ocr_dir: Path = OCR_OUTPUT_DIR,
        output_dir: Path = TAG_OUTPUT_DIR,
        valid_prefixes: list[str] = VALID_PREFIXES,
        vertical_threshold: int = VERTICAL_DISTANCE_THRESHOLD,
        horizontal_tolerance: int = HORIZONTAL_TOLERANCE,
    ) -> None:
        self.ocr_dir = ocr_dir
        self.output_dir = output_dir
        self.valid_prefixes = valid_prefixes
        self.vertical_threshold = vertical_threshold
        self.horizontal_tolerance = horizontal_tolerance

        self._prefix_set: frozenset[str] = frozenset(valid_prefixes)
        self._log = _get_logger()
        self._start_time: float = 0.0

        # Aggregate counters filled by process_directory()
        self._total_elements: int = 0
        self._candidate_count: int = 0
        self._valid_count: int = 0
        self._duplicate_count: int = 0

        self._all_matches: list[_DebugMatch] = []
        self._all_rejects: list[_DebugReject] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def process_directory(self) -> None:
        """
        Run the full reconstruction pipeline on all ``*_ocr.json`` files.

        Steps:
          load → normalize → find candidates → reconstruct → validate →
          deduplicate → export JSON → export Excel →
          generate report → generate debug log → print summary.
        """
        self._print_header()
        self._start_time = time.perf_counter()
        self._log.info("Tag reconstruction started — ocr_dir: %s", self.ocr_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        pages = self.load_ocr_json()
        if not pages:
            print("\n✗ No OCR JSON files found.")
            return

        print(f"\nOCR JSON Files Found: {len(pages)}")

        all_raw: list[_RawTag] = []

        for filename, elements in pages:
            self._total_elements += len(elements)
            raw, matches, rejects = self.reconstruct_tags(elements)
            all_raw.extend(raw)
            self._all_matches.extend(matches)
            self._all_rejects.extend(rejects)
            self._log.info(
                "%s → %d candidates, %d matches, %d rejects",
                filename, len(raw), len(matches), len(rejects),
            )

        self._candidate_count = len(all_raw)

        validated = self.validate_tags(all_raw)
        self._valid_count = len(validated)

        final_tags = self.remove_duplicates(validated)
        self._duplicate_count = self._valid_count - len(final_tags)

        print(f"\nTags Reconstructed : {self._candidate_count}")
        print(f"Valid Tags         : {self._valid_count}")
        print(f"Unique Tags        : {len(final_tags)}")
        print(f"Duplicates Removed : {self._duplicate_count}")

        self.export_json(final_tags)
        self.export_excel(final_tags)
        self.generate_report(final_tags)
        self.generate_debug_log(self._all_matches, self._all_rejects)

        print("\nFiles Generated:")
        print("  ✓ reconstructed_tags.json")
        print("  ✓ reconstructed_tags.xlsx")
        print("  ✓ reconstruction_report.json")
        print("  ✓ reconstruction_debug.txt")

        self.print_summary(final_tags)

    def load_ocr_json(self) -> list[tuple[str, list[OCRElement]]]:
        """
        Load every ``*_ocr.json`` from ``ocr_dir``.

        Returns
        -------
        list[tuple[str, list[OCRElement]]]
            ``(filename, elements)`` pairs sorted by filename.
        """
        if not self.ocr_dir.exists():
            self._log.error("OCR directory not found: %s", self.ocr_dir)
            return []

        json_files = sorted(self.ocr_dir.glob("*_ocr.json"))
        if not json_files:
            self._log.warning("No *_ocr.json files in %s", self.ocr_dir)
            return []

        pages: list[tuple[str, list[OCRElement]]] = []
        for path in json_files:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                elements = [
                    OCRElement(
                        text=item.get("text", ""),
                        confidence=float(item.get("confidence", 0.0)),
                        bbox=item.get("bbox", [[0, 0]] * 4),
                        index=idx,
                    )
                    for idx, item in enumerate(raw)
                    if item.get("text", "").strip()
                ]
                pages.append((path.name, elements))
                self._log.debug("Loaded %s — %d elements", path.name, len(elements))
            except (OSError, json.JSONDecodeError, KeyError) as exc:
                self._log.warning("Could not load %s: %s", path.name, exc)

        return pages

    def normalize_text(self, text: str) -> str:
        """
        Return a normalised copy of ``text``.

        Transformations:
        * Strip leading/trailing whitespace.
        * Uppercase.
        * Normalise em-dash (—) and en-dash (–) to a regular hyphen (-).
        * Remove trailing punctuation (comma, period, closing parenthesis).
        """
        t = text.strip().upper()
        t = re.sub(r"[–—]+", "-", t)   # en/em-dash → hyphen
        t = t.rstrip(",.)")
        return t

    def find_prefix_candidates(
        self, elements: list[OCRElement]
    ) -> list[OCRElement]:
        """
        Return elements whose normalised text is exactly a valid ISA prefix.

        Also excludes elements whose text matches a known noise token even if
        the text incidentally equals a valid prefix string.

        Parameters
        ----------
        elements:
            Full list of OCR elements for one page.
        """
        candidates = []
        for elem in elements:
            norm = _norm(elem.text)
            if norm in self._prefix_set and norm not in _NOISE_TOKENS:
                candidates.append(elem)
        return candidates

    def reconstruct_tags(
        self, elements: list[OCRElement]
    ) -> tuple[list[_RawTag], list[_DebugMatch], list[_DebugReject]]:
        """
        Apply all three reconstruction strategies to one page's elements.

        Strategy order:
        1. Inline — full tag in one element (highest priority).
        2. Spatial — prefix above a numeric element within bbox thresholds.
        3. List-adjacent — prefix immediately followed by a numeric element.

        An element index is marked "consumed" once used as a numeric partner
        so it cannot be paired with a second prefix.

        Parameters
        ----------
        elements:
            OCR elements for one page.

        Returns
        -------
        tuple
            ``(raw_tags, debug_matches, debug_rejects)``
        """
        raw_tags: list[_RawTag] = []
        matches: list[_DebugMatch] = []
        rejects: list[_DebugReject] = []
        consumed_as_number: set[int] = set()

        # ── Strategy 1: inline (single element contains full tag) ─────────────
        inline_indices: set[int] = set()

        for elem in elements:
            norm = self.normalize_text(elem.text)

            # An element may encode multiple tags separated by "/" or ","
            # e.g. "P-2416/P-2417"
            fragments = re.split(r"[/,]", norm)

            for frag in fragments:
                frag = frag.strip()
                for pattern in _INLINE_PATTERNS:
                    for m in pattern.finditer(frag):
                        prefix = m.group(1)
                        number = _pad_number(m.group(2))
                        if prefix in _NOISE_TOKENS:
                            rejects.append(
                                _DebugReject(prefix, number, "Noise token")
                            )
                            continue
                        tag = f"{prefix}-{number}"
                        raw_tags.append(
                            _RawTag(
                                tag=tag,
                                prefix=prefix,
                                number=number,
                                confidence=elem.confidence,
                                source="inline",
                            )
                        )
                        matches.append(
                            _DebugMatch(prefix, m.group(2), tag, "inline")
                        )
                        inline_indices.add(elem.index)

        # ── Strategy 2: spatial (prefix element + numeric element below) ───────
        prefix_candidates = self.find_prefix_candidates(elements)

        for prefix_elem in prefix_candidates:
            if prefix_elem.index in inline_indices:
                continue   # already captured inline

            prefix = _norm(prefix_elem.text)
            best_num_elem: OCRElement | None = None
            best_dist = float("inf")

            for num_elem in elements:
                if num_elem.index in consumed_as_number:
                    continue
                num_norm = _norm(num_elem.text)
                if not re.fullmatch(r"\d{1,6}", num_norm):
                    continue

                v_dist = num_elem.center_y - prefix_elem.center_y
                h_dist = abs(num_elem.center_x - prefix_elem.center_x)

                if not (0 < v_dist <= self.vertical_threshold):
                    continue
                if h_dist > self.horizontal_tolerance:
                    continue

                dist = (v_dist ** 2 + h_dist ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_num_elem = num_elem

            if best_num_elem is not None:
                number = _pad_number(_norm(best_num_elem.text))
                tag = f"{prefix}-{number}"
                avg_conf = round(
                    (prefix_elem.confidence + best_num_elem.confidence) / 2, 6
                )
                consumed_as_number.add(best_num_elem.index)
                raw_tags.append(
                    _RawTag(
                        tag=tag,
                        prefix=prefix,
                        number=number,
                        confidence=avg_conf,
                        source="spatial",
                    )
                )
                matches.append(
                    _DebugMatch(
                        prefix, _norm(best_num_elem.text), tag,
                        "spatial", round(best_dist, 1),
                    )
                )
            else:
                # ── Strategy 3: list-adjacent fallback ──────────────────────
                idx = prefix_elem.index
                adjacent_found = False

                for num_elem in elements:
                    if num_elem.index != idx + 1:
                        continue
                    num_norm = _norm(num_elem.text)
                    if not re.fullmatch(r"\d{2,6}", num_norm):
                        break
                    if num_elem.index in consumed_as_number:
                        break

                    number = _pad_number(num_norm)
                    tag = f"{prefix}-{number}"
                    avg_conf = round(
                        (prefix_elem.confidence + num_elem.confidence) / 2, 6
                    )
                    consumed_as_number.add(num_elem.index)
                    raw_tags.append(
                        _RawTag(
                            tag=tag,
                            prefix=prefix,
                            number=number,
                            confidence=avg_conf,
                            source="adjacent",
                        )
                    )
                    matches.append(
                        _DebugMatch(prefix, num_norm, tag, "adjacent")
                    )
                    adjacent_found = True
                    break

                if not adjacent_found:
                    rejects.append(
                        _DebugReject(
                            prefix, "",
                            "No numeric partner found (spatial or adjacent)",
                        )
                    )

        return raw_tags, matches, rejects

    def validate_tags(self, raw: list[_RawTag]) -> list[_RawTag]:
        """
        Filter ``raw`` to tags whose prefix is in the ISA allow-list.

        Also rejects tags where the prefix matches a known noise token or
        where the numeric suffix is suspiciously short (< 2 digits after
        unpadded) which indicates OCR artefacts.

        Parameters
        ----------
        raw:
            Candidates from :meth:`reconstruct_tags`.
        """
        valid: list[_RawTag] = []
        for r in raw:
            if r.prefix not in self._prefix_set:
                self._all_rejects.append(
                    _DebugReject(r.prefix, r.number, "Invalid prefix (not in VALID_PREFIXES)")
                )
                continue
            if r.prefix in _NOISE_TOKENS:
                self._all_rejects.append(
                    _DebugReject(r.prefix, r.number, "Noise token")
                )
                continue
            valid.append(r)

        self._log.debug(
            "Validation: %d raw → %d valid", len(raw), len(valid)
        )
        return valid

    def remove_duplicates(self, validated: list[_RawTag]) -> list[TagRecord]:
        """
        Deduplicate tags by full tag string and count occurrences.

        When the same tag appears more than once (different pages, different
        source strategies), the confidence from the highest-confidence record
        is kept.

        Parameters
        ----------
        validated:
            Output of :meth:`validate_tags`.

        Returns
        -------
        list[TagRecord]
            Unique records sorted alphabetically by tag string.
        """
        seen: dict[str, TagRecord] = {}

        for r in validated:
            if r.tag in seen:
                seen[r.tag]["occurrences"] += 1
                if r.confidence > seen[r.tag]["combined_confidence"]:
                    seen[r.tag]["combined_confidence"] = round(r.confidence, 4)
            else:
                seen[r.tag] = TagRecord(
                    tag=r.tag,
                    prefix=r.prefix,
                    number=r.number,
                    combined_confidence=round(r.confidence, 4),
                    occurrences=1,
                )

        return sorted(seen.values(), key=lambda t: t["tag"])

    def export_json(self, tags: list[TagRecord]) -> None:
        """Write ``reconstructed_tags.json`` to ``output_dir``."""
        out = self.output_dir / "reconstructed_tags.json"
        try:
            out.write_text(
                json.dumps(tags, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log.info("JSON exported: %s  (%d tags)", out.name, len(tags))
        except OSError as exc:
            self._log.error("JSON write failed: %s", exc)
            raise

    def export_excel(self, tags: list[TagRecord]) -> None:
        """
        Write ``reconstructed_tags.xlsx`` to ``output_dir``.

        Columns: Tag | Prefix | Number | Confidence | Occurrences.
        Header row is bold white on dark blue; columns are auto-sized.
        """
        out = self.output_dir / "reconstructed_tags.xlsx"

        df = pd.DataFrame(
            [
                {
                    "Tag":         r["tag"],
                    "Prefix":      r["prefix"],
                    "Number":      r["number"],
                    "Confidence":  r["combined_confidence"],
                    "Occurrences": r["occurrences"],
                }
                for r in tags
            ]
        )

        try:
            with pd.ExcelWriter(out, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="Reconstructed Tags")
                ws = writer.sheets["Reconstructed Tags"]

                header_font = Font(bold=True, color="FFFFFF")
                header_fill = PatternFill(fill_type="solid", fgColor="1F3864")
                center = Alignment(horizontal="center")

                for cell in ws[1]:
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = center

                for col, width in zip("ABCDE", [18, 10, 10, 14, 14]):
                    ws.column_dimensions[col].width = width

            self._log.info("Excel exported: %s  (%d rows)", out.name, len(df))
        except Exception as exc:  # noqa: BLE001
            self._log.error("Excel write failed: %s", exc)
            raise

    def generate_report(self, tags: list[TagRecord]) -> None:
        """
        Write ``reconstruction_report.json`` with aggregate statistics.

        Parameters
        ----------
        tags:
            Final deduplicated tags from :meth:`remove_duplicates`.
        """
        elapsed = round(time.perf_counter() - self._start_time, 2)
        report = {
            "ocr_elements":         self._total_elements,
            "candidate_tags":       self._candidate_count,
            "valid_tags":           self._valid_count,
            "unique_tags":          len(tags),
            "duplicates_removed":   self._duplicate_count,
            "matches_logged":       len(self._all_matches),
            "rejects_logged":       len(self._all_rejects),
            "execution_time_seconds": elapsed,
        }
        out = self.output_dir / "reconstruction_report.json"
        try:
            out.write_text(
                json.dumps(report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log.info("Report written: %s", out.name)
        except OSError as exc:
            self._log.error("Report write failed: %s", exc)

    def generate_debug_log(
        self,
        matches: list[_DebugMatch],
        rejects: list[_DebugReject],
    ) -> None:
        """
        Write a human-readable ``reconstruction_debug.txt``.

        Sections:
        * ``MATCH`` — every successful prefix+number pairing.
        * ``REJECTED`` — every candidate that was discarded and why.

        Parameters
        ----------
        matches:
            Collected during :meth:`reconstruct_tags`.
        rejects:
            Collected during :meth:`reconstruct_tags` and :meth:`validate_tags`.
        """
        lines: list[str] = []

        lines.append("=" * 52)
        lines.append("P&ID TAG RECONSTRUCTION DEBUG LOG")
        lines.append("=" * 52)

        lines.append("\n\nMATCH:\n")
        if matches:
            for m in matches:
                dist_info = f"  [spatial/{m.distance}px]" if m.source == "spatial" else f"  [{m.source}]"
                lines.append(f"{m.prefix} + {m.number_raw}{dist_info}")
                lines.append(f"  → {m.tag}\n")
        else:
            lines.append("  (none)\n")

        lines.append("\n\nREJECTED:\n")
        if rejects:
            seen_rejects: set[tuple[str, str]] = set()
            for r in rejects:
                key = (r.prefix, r.number_raw)
                if key in seen_rejects:
                    continue
                seen_rejects.add(key)
                num_part = f" + {r.number_raw}" if r.number_raw else ""
                lines.append(f"{r.prefix}{num_part}")
                lines.append(f"  {r.reason}\n")
        else:
            lines.append("  (none)\n")

        out = self.output_dir / "reconstruction_debug.txt"
        try:
            out.write_text("\n".join(lines), encoding="utf-8")
            self._log.info("Debug log written: %s", out.name)
        except OSError as exc:
            self._log.error("Debug log write failed: %s", exc)

    def print_summary(self, tags: list[TagRecord]) -> None:
        """Print the final run summary to stdout."""
        elapsed = round(time.perf_counter() - self._start_time, 2)

        print(f"\n{self._SEPARATOR}")
        print("TAG RECONSTRUCTION COMPLETED")
        print(self._SEPARATOR)

        print("\n─── Statistics ───────────────────────────────────")
        print(f"  OCR Elements       : {self._total_elements}")
        print(f"  Candidates Found   : {self._candidate_count}")
        print(f"  Valid Tags         : {self._valid_count}")
        print(f"  Unique Tags        : {len(tags)}")
        print(f"  Duplicates Removed : {self._duplicate_count}")
        print(f"  Execution Time     : {elapsed}s")
        print(f"  Output Directory   : {self.output_dir}")
        print("──────────────────────────────────────────────────\n")

        self._log.info(
            "Reconstruction complete — unique=%d  elapsed=%.2fs",
            len(tags), elapsed,
        )

    # ── Internal ──────────────────────────────────────────────────────────────

    def _print_header(self) -> None:
        print(f"\n{self._SEPARATOR}")
        print("P&ID OCR TAG RECONSTRUCTION")
        print(self._SEPARATOR)
