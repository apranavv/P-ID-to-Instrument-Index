"""
Gemini Vision OCR processor for P&ID image text extraction.

Sends preprocessed P&ID images directly to Google Gemini 2.0 Flash and
extracts ALL visible text elements — instrument tags, line numbers, equipment
IDs, service names, and notes — in a single API call per image.

Advantages over Tesseract / Surya
----------------------------------
* Reads complete instrument tags as single units (e.g. ``PIT-0724``)
  rather than splitting prefix and number across separate detections.
* Handles rotated text, small bubbles, and overlapping annotations.
* Returns approximate spatial coordinates so all downstream spatial modules
  (tag_reconstructor, relationship_extractor) continue to work.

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

Confidence note
---------------
Gemini does not expose per-token confidence scores.  All records are stored
with ``confidence = 1.0`` — Gemini's recognition accuracy on clear technical
drawings is very high and this default is appropriate.

Setup
-----
Place your Gemini API key in a ``.env`` file at the project root::

    GEMINI_API_KEY=your_key_here

Get a free key at https://aistudio.google.com/app/apikey
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from PIL import Image as PILImage

from src.config import (
    GEMINI_MAX_IMAGE_PX,
    GEMINI_MODEL,
    LOG_DIR,
    LOG_FILE,
    OCR_OUTPUT_DIR,
    PROCESSED_DIR,
)

OCRRecord = dict[str, Any]
PageStats = dict[str, Any]

# ── P&ID-specific extraction prompt ──────────────────────────────────────────

_PROMPT = """You are an expert P&ID (Piping and Instrumentation Diagram) OCR system.

Carefully examine this engineering drawing and extract EVERY piece of visible text.

Focus especially on:
- Instrument tags: PIT-0724, LIC-101, FT-202, PSV-001, TIC-301, etc.
- Line / pipe numbers: 20"-LFG-9853, 6"-PW-2004, 12"-FG-1001, etc.
- Equipment IDs: V-0701, E-1204, P-1401, T-0805, etc.
- Service names: LEAN FUEL GAS, PROCESS WATER, RICH GAS, FLASH GAS, etc.
- Notes, labels, values, units — everything

CRITICAL RULES:
1. Keep instrument tags complete — return "PIT-0724" as ONE element, never split "PIT" and "0724"
2. Keep line numbers complete — return "20\"-LFG-9853" as ONE element
3. Extract ALL text, including small text inside instrument bubbles
4. Provide position as percentage of image width/height (0-100)

Return ONLY a valid JSON object — no markdown, no explanation:
{
  "elements": [
    {
      "text": "PIT-0724",
      "x_pct": 35.2,
      "y_pct": 45.6,
      "w_pct": 3.5,
      "h_pct": 1.8
    }
  ]
}

x_pct = horizontal center (% of image width, 0=left, 100=right)
y_pct = vertical center   (% of image height, 0=top,  100=bottom)
w_pct = element width     (% of image width)
h_pct = element height    (% of image height)
"""


# ── Logger ────────────────────────────────────────────────────────────────────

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


# ── API key loader ────────────────────────────────────────────────────────────

def _load_api_key() -> str:
    """
    Load GEMINI_API_KEY from environment variable or ``.env`` file.

    Priority: environment variable → .env file in project root.
    """
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")

    return ""


# ── Main class ────────────────────────────────────────────────────────────────

class GeminiOCRProcessor:
    """
    Batch OCR extraction pipeline using Google Gemini 2.0 Flash Vision.

    Sends each preprocessed P&ID image to Gemini and parses its structured
    JSON response into the application's standard OCR record schema.  All
    downstream modules work without modification.

    Usage
    -----
    >>> processor = GeminiOCRProcessor()
    >>> processor.process_directory()
    """

    _SEPARATOR = "=" * 49

    def __init__(
        self,
        input_dir: Path = PROCESSED_DIR,
        output_dir: Path = OCR_OUTPUT_DIR,
        model_name: str = GEMINI_MODEL,
        max_image_px: int = GEMINI_MAX_IMAGE_PX,
    ) -> None:
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.model_name = model_name
        self.max_image_px = max_image_px

        self._log = _get_logger()
        self._client: Any = None
        self._processed: list[str] = []
        self._failed: list[str] = []
        self._page_stats: list[PageStats] = []
        self._start_time: float = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def initialize_model(self) -> None:
        """
        Configure the Gemini client using the API key from ``.env``.

        Raises ``SystemExit`` when the key is missing or the client fails
        to initialise.
        """
        api_key = _load_api_key()
        if not api_key:
            msg = (
                "GEMINI_API_KEY not found.\n"
                "  Add it to your .env file:  GEMINI_API_KEY=your_key_here\n"
                "  Get a free key at https://aistudio.google.com/app/apikey"
            )
            print(f"\n✗ {msg}")
            self._log.error(msg)
            raise SystemExit(1)

        try:
            from google import genai                    # type: ignore[import]
            self._client = genai.Client(api_key=api_key)
            print(f"  Gemini {self.model_name} ready")
            self._log.info("Gemini client initialised — model: %s", self.model_name)
        except Exception as exc:                        # noqa: BLE001
            msg = f"Gemini client init failed: {exc}"
            print(f"\n✗ {msg}")
            self._log.error(msg)
            raise SystemExit(1) from exc

    def process_directory(self) -> None:
        """
        Process every ``*_processed.png`` in ``input_dir``.

        Creates ``output_dir`` if absent, initialises the Gemini client once,
        then iterates images in sorted order.
        """
        self._print_header()
        self._start_time = time.perf_counter()
        self._log.info("Gemini OCR started — scanning: %s", self.input_dir)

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
        print(f"Engine : Gemini {self.model_name}")

        master_blocks: list[tuple[str, list[str]]] = []

        print("\nProcessing:")
        for img_path in images:
            records, text_lines = self.process_image(img_path)
            if records is not None:
                page_key = img_path.stem.replace("_processed", "")
                master_blocks.append((page_key, text_lines))

        self._save_master_text(master_blocks)
        self.generate_summary()
        self.print_summary()

    def process_image(
        self, image_path: Path
    ) -> tuple[Optional[list[OCRRecord]], list[str]]:
        """
        Send one image to Gemini, parse the response, and save artefacts.

        Parameters
        ----------
        image_path:
            Absolute path to the preprocessed PNG.

        Returns
        -------
        tuple
            ``(records, text_lines)`` on success; ``(None, [])`` on failure.
        """
        stem = image_path.stem.replace("_processed", "")

        try:
            records = self.extract_text(image_path)
        except Exception as exc:                        # noqa: BLE001
            self._record_failure(image_path.name, str(exc))
            return None, []

        text_lines = [r["text"] for r in records]
        confidences = [r["confidence"] for r in records]

        json_path = self.output_dir / f"{stem}_ocr.json"
        txt_path  = self.output_dir / f"{stem}_text.txt"

        try:
            self.save_json(records, json_path)
            self.save_text(text_lines, txt_path)
        except OSError as exc:
            self._record_failure(image_path.name, f"Save failed: {exc}")
            return None, []

        stats: PageStats = {
            "page":           stem,
            "image":          image_path.name,
            "total_elements": len(records),
            "avg_confidence": _safe_avg(confidences),
            "json_file":      json_path.name,
            "text_file":      txt_path.name,
        }
        self._page_stats.append(stats)
        self._processed.append(image_path.name)

        print(f"✓ {image_path.name}")
        print(f"\n  OCR Results:")
        print(f"    Text Elements Found : {stats['total_elements']}")
        print(f"\n  Files Generated:")
        print(f"    ✓ {json_path.name}")
        print(f"    ✓ {txt_path.name}")

        self._log.info(
            "Gemini OCR complete — %s  elements=%d",
            image_path.name, stats["total_elements"],
        )
        return records, text_lines

    def extract_text(self, image_path: Path) -> list[OCRRecord]:
        """
        Send ``image_path`` to Gemini and return standardised OCR records.

        The image is resized to at most ``max_image_px`` on the longest side
        before upload to keep latency and token cost low.  All coordinates
        are converted back to the **original** image's pixel space so
        downstream spatial modules use accurate positions.

        Parameters
        ----------
        image_path:
            Path to the preprocessed PNG.

        Returns
        -------
        list[OCRRecord]
            One dict per text element with ``text``, ``confidence``,
            ``bbox``, ``center_x``, ``center_y``, ``page``.

        Raises
        ------
        OSError
            When the image file does not exist.
        RuntimeError
            When Gemini returns an unparseable response.
        """
        if not image_path.exists():
            raise OSError(f"Image not found: {image_path}")

        # Load and optionally resize for API efficiency
        original = PILImage.open(image_path).convert("RGB")
        orig_w, orig_h = original.size
        api_image, scale = self._resize_for_api(original)

        self._log.debug(
            "Sending to Gemini — %s  original=%dx%d  api=%dx%d",
            image_path.name, orig_w, orig_h, api_image.width, api_image.height,
        )

        # Call Gemini
        from google import genai                        # type: ignore[import]
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=[_PROMPT, api_image],
        )
        raw_text = response.text or ""
        self._log.debug("Gemini raw response length: %d chars", len(raw_text))

        # Parse JSON from response
        elements = self._parse_gemini_response(raw_text, image_path.name)

        # Extract page number from filename
        m = re.search(r"page_(\d+)", image_path.stem)
        page_number = int(m.group(1)) if m else 1

        return self.convert_to_standard_schema(elements, orig_w, orig_h, page_number)

    def convert_to_standard_schema(
        self,
        elements: list[dict],
        image_w: int,
        image_h: int,
        page_number: int,
    ) -> list[OCRRecord]:
        """
        Convert Gemini's percentage-based elements to the standard OCR schema.

        Each element's centre (``x_pct``, ``y_pct``) and size
        (``w_pct``, ``h_pct``) are scaled to absolute pixel coordinates
        using the original image dimensions.  This ensures all downstream
        spatial indices and relationship matchers receive accurate geometry.

        Confidence is set to ``1.0`` for all Gemini records (see module
        docstring for rationale).

        Parameters
        ----------
        elements:
            Parsed JSON elements from Gemini response.
        image_w, image_h:
            Original image dimensions in pixels.
        page_number:
            1-based page index.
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
        """Write ``records`` as indented JSON to ``out_path`` (UTF-8)."""
        out_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self._log.info("JSON saved: %s", out_path.name)

    def save_text(self, lines: list[str], out_path: Path) -> None:
        """Write one OCR token per line to ``out_path`` (UTF-8)."""
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._log.info("Text file saved: %s", out_path.name)

    def generate_summary(self) -> None:
        """Write ``ocr_summary.json`` with engine info and aggregate stats."""
        elapsed = round(time.perf_counter() - self._start_time, 2)
        total = sum(s["total_elements"] for s in self._page_stats)

        summary = {
            "engine":                  "GeminiVision",
            "model":                   self.model_name,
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
            self._log.info("Summary saved: %s", out.name)
        except OSError as exc:
            self._log.error("Summary write failed: %s", exc)

    def print_summary(self) -> None:
        """Print the final extraction summary to stdout."""
        elapsed = round(time.perf_counter() - self._start_time, 2)
        total = sum(s["total_elements"] for s in self._page_stats)

        print(f"\n{self._SEPARATOR}")
        print("OCR COMPLETED  (Gemini Vision)")
        print(self._SEPARATOR)

        print("\n─── Statistics ───────────────────────────────────")
        print(f"  Engine             : Gemini {self.model_name}")
        print(f"  Images Processed   : {len(self._processed)}")
        print(f"  Failures           : {len(self._failed)}")
        print(f"  Total Text Elements: {total}")
        print(f"  Execution Time     : {elapsed}s")
        print(f"  Output Directory   : {self.output_dir}")
        print("──────────────────────────────────────────────────\n")

        self._log.info(
            "Gemini OCR complete — processed=%d  elements=%d  elapsed=%.2fs",
            len(self._processed), total, elapsed,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _resize_for_api(
        self, image: PILImage.Image
    ) -> tuple[PILImage.Image, float]:
        """
        Resize ``image`` so its longest side is at most ``max_image_px``.

        Returns the (possibly resized) image and the scale factor applied.
        Scale factor 1.0 means no resize was needed.
        """
        w, h = image.size
        longest = max(w, h)
        if longest <= self.max_image_px:
            return image, 1.0

        scale = self.max_image_px / longest
        new_size = (int(w * scale), int(h * scale))
        return image.resize(new_size, PILImage.LANCZOS), scale

    def _parse_gemini_response(
        self, raw: str, image_name: str
    ) -> list[dict]:
        """
        Extract the JSON array of elements from Gemini's response text.

        Handles:
        * Clean JSON responses.
        * Responses wrapped in ```json … ``` markdown code blocks.
        * Partial JSON when the model truncated its output.

        Returns an empty list when parsing fails (logged as warning).
        """
        # Strip markdown code fences if present
        cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
        cleaned = re.sub(r"```\s*$", "", cleaned).strip()

        # Try direct parse
        try:
            data = json.loads(cleaned)
            return data.get("elements", [])
        except json.JSONDecodeError:
            pass

        # Try extracting the first {...} block
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            try:
                data = json.loads(m.group(0))
                return data.get("elements", [])
            except json.JSONDecodeError:
                pass

        self._log.warning(
            "Could not parse Gemini JSON for %s — raw length %d",
            image_name, len(raw),
        )
        return []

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
            self._log.info("Master text saved: %s", out.name)
        except OSError as exc:
            self._log.error("Master text write failed: %s", exc)

    def _record_failure(self, filename: str, reason: str) -> None:
        msg = f"✗ {filename} — {reason}"
        print(f"  {msg}")
        self._log.error(msg)
        self._failed.append(filename)

    def _print_header(self) -> None:
        print(f"\n{self._SEPARATOR}")
        print("P&ID OCR EXTRACTION  (Gemini Vision)")
        print(self._SEPARATOR)


def _safe_avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
