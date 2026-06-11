"""
OpenAI GPT-4o-mini Vision OCR processor for P&ID image text extraction.

Sends preprocessed P&ID images to OpenAI's vision model and extracts all
visible text — instrument tags, line numbers, equipment IDs, service names,
and notes — returning results in the application's standard OCR schema so
every downstream module works without modification.

Why GPT-4o-mini
---------------
* Reads complete instrument tags as single units (e.g. ``PIT-0724``)
  rather than splitting them like Tesseract does.
* Handles small text inside instrument bubbles, rotated annotations, and
  dense technical drawings.
* Cost: approximately $0.01–0.05 per P&ID image at ``detail="high"``.
* Free $5 credit on new OpenAI accounts covers ~100–500 images.

Output schema  (identical to all other processors)
----------------------------------------------------
::

    {
        "text":       "PIT-0724",
        "confidence": 1.0,
        "bbox":       [[x1,y1],[x2,y1],[x2,y2],[x1,y2]],
        "center_x":   250.0,
        "center_y":   180.0,
        "page":       1
    }

Setup
-----
Add your OpenAI API key to ``.env``::

    OPENAI_API_KEY=sk-...

Get a key at https://platform.openai.com/api-keys
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from PIL import Image as PILImage

from src.config import (
    LOG_DIR,
    LOG_FILE,
    OCR_OUTPUT_DIR,
    OPENAI_MAX_IMAGE_PX,
    OPENAI_MAX_TOKENS,
    OPENAI_MODEL,
    PROCESSED_DIR,
)

OCRRecord = dict[str, Any]
PageStats = dict[str, Any]

# ── P&ID extraction prompt ────────────────────────────────────────────────────

_PROMPT = """You are an expert at reading engineering P&ID (Piping and Instrumentation Diagram) drawings.

Analyze this P&ID image carefully and return TWO things in one JSON response:

1. ALL visible text in the drawing ("elements" array)
2. A complete structured instrument table ("instruments" array)

Return ONLY this JSON structure — no other text:
{
  "elements": [
    {
      "text": "<exact text visible in drawing>",
      "x_pct": <0-100>,
      "y_pct": <0-100>,
      "w_pct": <2>,
      "h_pct": <1>
    }
  ],
  "instruments": [
    {
      "tag": "<complete instrument tag e.g. PIT-0724>",
      "line_number": "<pipe line designation e.g. 20\\"-LFG-9853, or empty string>",
      "equipment_id": "<equipment tag e.g. V-0701, or empty string>",
      "service": "<process fluid/service e.g. LEAN FUEL GAS, or empty string>",
      "x_pct": <0-100>,
      "y_pct": <0-100>
    }
  ]
}

RULES for "elements":
- Include EVERY piece of text you can see in the drawing
- Return instrument tags as COMPLETE units: write "PIT-0724" not "PIT" and "0724" separately
- Include line numbers, equipment IDs, service names, notes, values, units
- x_pct/y_pct: centre position as % of image dimensions (0=left/top, 100=right/bottom)
- w_pct/h_pct: approximate element size as % of image dimensions

RULES for "instruments":
- Include EVERY instrument tag visible inside circles, bubbles, or hexagons
- tag: complete tag with ISA letter prefix and number (e.g. "FIT-1023", "PCV-0412")
- line_number: the pipe/line designation closest to this instrument (format: diameter"-service-number)
- equipment_id: the vessel, exchanger, or pump this instrument is associated with (e.g. "V-0701")
- service: the process fluid or service description (e.g. "LEAN FUEL GAS", "PROCESS WATER")
- Use "" for any value you cannot confidently determine from the drawing
"""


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


def _load_api_key() -> str:
    """Load OPENAI_API_KEY from environment or .env file."""
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key:
        return key
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _safe_avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


class OpenAIOCRProcessor:
    """
    Batch OCR extraction pipeline using OpenAI GPT-4o-mini Vision.

    Sends each preprocessed P&ID image to the OpenAI API and parses its
    structured JSON response into the standard OCR record schema.  All
    downstream modules (tag_reconstructor, relationship_extractor, etc.)
    work without any modification.

    Usage
    -----
    >>> processor = OpenAIOCRProcessor()
    >>> processor.process_directory()
    """

    _SEPARATOR = "=" * 49

    def __init__(
        self,
        input_dir: Path = PROCESSED_DIR,
        output_dir: Path = OCR_OUTPUT_DIR,
        model: str = OPENAI_MODEL,
        max_image_px: int = OPENAI_MAX_IMAGE_PX,
        max_tokens: int = OPENAI_MAX_TOKENS,
    ) -> None:
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.model = model
        self.max_image_px = max_image_px
        self.max_tokens = max_tokens

        self._log = _get_logger()
        self._client: Any = None
        self._processed: list[str] = []
        self._failed: list[str] = []
        self._page_stats: list[PageStats] = []
        self._start_time: float = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def initialize_model(self) -> None:
        """
        Initialise the OpenAI client using the key from ``.env``.

        Raises ``SystemExit`` when the key is missing.
        """
        api_key = _load_api_key()
        if not api_key:
            msg = (
                "OPENAI_API_KEY not found.\n"
                "  Add to .env:  OPENAI_API_KEY=sk-...\n"
                "  Get a key at https://platform.openai.com/api-keys"
            )
            print(f"\n✗ {msg}")
            self._log.error(msg)
            raise SystemExit(1)

        try:
            from openai import OpenAI          # type: ignore[import]
            self._client = OpenAI(api_key=api_key)
            # Quick connectivity check
            models = self._client.models.list()
            print(f"  OpenAI {self.model} ready")
            self._log.info("OpenAI client initialised — model: %s", self.model)
        except Exception as exc:               # noqa: BLE001
            msg = f"OpenAI init failed: {exc}"
            print(f"\n✗ {msg}")
            self._log.error(msg)
            raise SystemExit(1) from exc

    def process_directory(self) -> None:
        """Process every ``*_processed.png`` in ``input_dir``."""
        self._print_header()
        self._start_time = time.perf_counter()
        self._log.info("OpenAI OCR started — scanning: %s", self.input_dir)

        if not self.input_dir.exists():
            print(f"\n✗ Processed directory not found: {self.input_dir}")
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.initialize_model()

        images = sorted(self.input_dir.glob("*_processed.png"))
        if not images:
            print(f"\n✗ No *_processed.png files found in {self.input_dir}")
            return

        print(f"\nFound {len(images)} image{'s' if len(images) != 1 else ''}")
        print(f"Engine : OpenAI {self.model}")

        master_blocks: list[tuple[str, list[str]]] = []
        all_instruments: list[dict] = []

        print("\nProcessing:")
        for img_path in images:
            records, text_lines, instruments = self.process_image(img_path)
            if records is not None:
                page_key = img_path.stem.replace("_processed", "")
                master_blocks.append((page_key, text_lines))
                for instr in instruments:
                    instr["page"] = page_key
                all_instruments.extend(instruments)

        self._save_direct_extraction(all_instruments)
        self._save_master_text(master_blocks)
        self.generate_summary()
        self.print_summary()

    def process_image(
        self, image_path: Path
    ) -> tuple[Optional[list[OCRRecord]], list[str], list[dict]]:
        """Run OCR on one image and save JSON + text artefacts."""
        stem = image_path.stem.replace("_processed", "")

        try:
            records, instruments = self.extract_text(image_path)
        except Exception as exc:               # noqa: BLE001
            self._record_failure(image_path.name, str(exc))
            return None, [], []

        text_lines = [r["text"] for r in records]
        json_path = self.output_dir / f"{stem}_ocr.json"
        txt_path  = self.output_dir / f"{stem}_text.txt"

        try:
            self.save_json(records, json_path)
            self.save_text(text_lines, txt_path)
        except OSError as exc:
            self._record_failure(image_path.name, f"Save failed: {exc}")
            return None, [], []

        stats: PageStats = {
            "page":           stem,
            "image":          image_path.name,
            "total_elements": len(records),
            "avg_confidence": 1.0,
            "json_file":      json_path.name,
            "text_file":      txt_path.name,
        }
        self._page_stats.append(stats)
        self._processed.append(image_path.name)

        print(f"✓ {image_path.name}")
        print(f"\n  OCR Results:")
        print(f"    Text Elements Found : {stats['total_elements']}")
        print(f"    Instruments Found   : {len(instruments)}")
        print(f"\n  Files Generated:")
        print(f"    ✓ {json_path.name}")
        print(f"    ✓ {txt_path.name}")

        self._log.info(
            "OpenAI OCR complete — %s  elements=%d  instruments=%d",
            image_path.name, len(records), len(instruments),
        )
        return records, text_lines, instruments

    def extract_text(self, image_path: Path) -> tuple[list[OCRRecord], list[dict]]:
        """
        Send ``image_path`` to OpenAI Vision and return (ocr_records, instruments).

        The image is resized to at most ``max_image_px`` on the longest side,
        base64-encoded, and sent with ``detail="high"`` so the model tiles
        the image for fine-grained text reading.
        """
        if not image_path.exists():
            raise OSError(f"Image not found: {image_path}")

        original = PILImage.open(image_path).convert("RGB")
        orig_w, orig_h = original.size

        api_image = self._resize_for_api(original)
        b64 = self._to_base64(api_image)

        self._log.debug(
            "Sending to OpenAI — %s  original=%dx%d  api=%dx%d",
            image_path.name, orig_w, orig_h, api_image.width, api_image.height,
        )

        response = self._client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            max_tokens=self.max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{b64}",
                                "detail": "high",
                            },
                        },
                        {"type": "text", "text": _PROMPT},
                    ],
                }
            ],
        )

        raw = response.choices[0].message.content or ""
        self._log.debug("OpenAI response length: %d chars", len(raw))

        m = re.search(r"\d+", image_path.stem)
        page_number = int(m.group()) if m else 1

        elements, instruments = self._parse_response(raw, image_path.name)
        records = self.convert_to_standard_schema(elements, orig_w, orig_h, page_number)
        return records, instruments

    def convert_to_standard_schema(
        self,
        elements: list[dict],
        image_w: int,
        image_h: int,
        page_number: int,
    ) -> list[OCRRecord]:
        """
        Convert OpenAI's percentage-based elements to the standard OCR schema.

        Coordinates are scaled from percentage space to the original image's
        pixel space so all downstream spatial indices work correctly.
        """
        records: list[OCRRecord] = []

        for elem in elements:
            text = str(elem.get("text", "")).strip()
            if not text:
                continue

            x_pct = float(elem.get("x_pct", 50))
            y_pct = float(elem.get("y_pct", 50))
            w_pct = float(elem.get("w_pct", 2))
            h_pct = float(elem.get("h_pct", 1))

            cx = x_pct / 100.0 * image_w
            cy = y_pct / 100.0 * image_h
            hw = max(w_pct / 100.0 * image_w / 2, 10)
            hh = max(h_pct / 100.0 * image_h / 2, 8)

            bbox = [
                [int(cx - hw), int(cy - hh)],
                [int(cx + hw), int(cy - hh)],
                [int(cx + hw), int(cy + hh)],
                [int(cx - hw), int(cy + hh)],
            ]

            records.append({
                "text":       text,
                "confidence": 1.0,
                "bbox":       bbox,
                "center_x":   round(cx, 2),
                "center_y":   round(cy, 2),
                "page":       page_number,
            })

        return records

    def save_json(self, records: list[OCRRecord], out_path: Path) -> None:
        out_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self._log.info("JSON saved: %s", out_path.name)

    def save_text(self, lines: list[str], out_path: Path) -> None:
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._log.info("Text file saved: %s", out_path.name)

    def generate_summary(self) -> None:
        elapsed = round(time.perf_counter() - self._start_time, 2)
        total = sum(s["total_elements"] for s in self._page_stats)
        summary = {
            "engine":                  "OpenAI Vision",
            "model":                   self.model,
            "images_processed":        len(self._processed),
            "images_failed":           len(self._failed),
            "total_text_elements":     total,
            "processing_time_seconds": elapsed,
            "pages":                   self._page_stats,
        }
        out = self.output_dir / "ocr_summary.json"
        try:
            out.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:
            self._log.error("Summary write failed: %s", exc)

    def print_summary(self) -> None:
        elapsed = round(time.perf_counter() - self._start_time, 2)
        total = sum(s["total_elements"] for s in self._page_stats)

        print(f"\n{self._SEPARATOR}")
        print("OCR COMPLETED  (OpenAI Vision)")
        print(self._SEPARATOR)

        print("\n─── Statistics ───────────────────────────────────")
        print(f"  Engine             : OpenAI {self.model}")
        print(f"  Images Processed   : {len(self._processed)}")
        print(f"  Failures           : {len(self._failed)}")
        print(f"  Total Text Elements: {total}")
        print(f"  Execution Time     : {elapsed}s")
        print(f"  Output Directory   : {self.output_dir}")
        print("──────────────────────────────────────────────────\n")

        self._log.info(
            "OpenAI OCR complete — processed=%d  elements=%d  elapsed=%.2fs",
            len(self._processed), total, elapsed,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _resize_for_api(self, image: PILImage.Image) -> PILImage.Image:
        w, h = image.size
        if max(w, h) <= self.max_image_px:
            return image
        scale = self.max_image_px / max(w, h)
        return image.resize((int(w * scale), int(h * scale)), PILImage.LANCZOS)

    def _to_base64(self, image: PILImage.Image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _parse_response(self, raw: str, image_name: str) -> tuple[list[dict], list[dict]]:
        """Parse the JSON response from OpenAI, returning (elements, instruments)."""
        try:
            data = json.loads(raw)
            return data.get("elements", []), data.get("instruments", [])
        except json.JSONDecodeError:
            pass

        # Fallback: extract first JSON block
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                data = json.loads(m.group(0))
                return data.get("elements", []), data.get("instruments", [])
            except json.JSONDecodeError:
                pass

        self._log.warning("Could not parse OpenAI response for %s", image_name)
        return [], []

    def _save_direct_extraction(self, instruments: list[dict]) -> None:
        if not instruments:
            return
        out = self.output_dir / "direct_extraction.json"
        try:
            out.write_text(
                json.dumps(instruments, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log.info(
                "Direct extraction saved: %s  (%d instruments)", out.name, len(instruments)
            )
            print(f"\n  Direct Extraction  : {len(instruments)} instruments → {out.name}")
        except OSError as exc:
            self._log.error("Direct extraction write failed: %s", exc)

    def _save_master_text(self, blocks: list[tuple[str, list[str]]]) -> None:
        lines: list[str] = []
        for page_key, text_lines in blocks:
            num = page_key.replace("page_", "")
            lines.append(f"===== PAGE {num} =====\n")
            lines.extend(text_lines)
            lines.append("")
        out = self.output_dir / "all_pages_text.txt"
        try:
            out.write_text("\n".join(lines), encoding="utf-8")
        except OSError as exc:
            self._log.error("Master text write failed: %s", exc)

    def _record_failure(self, filename: str, reason: str) -> None:
        msg = f"✗ {filename} — {reason}"
        print(f"  {msg}")
        self._log.error(msg)
        self._failed.append(filename)

    def _print_header(self) -> None:
        print(f"\n{self._SEPARATOR}")
        print("P&ID OCR EXTRACTION  (OpenAI Vision)")
        print(self._SEPARATOR)
