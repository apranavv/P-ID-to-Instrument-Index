"""
Surya OCR processor for P&ID image text extraction.

Drop-in replacement for the Tesseract-based ``OCRProcessor``.  Produces an
**identical output schema** so every downstream module — tag_reconstructor,
relationship_extractor, instrument_index generation, Excel/JSON exports —
continues to work without any code changes.

Output schema (per detected text region)
-----------------------------------------
::

    {
        "text":       "PIT",
        "confidence": 0.98,
        "bbox":       [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],
        "center_x":   125.0,
        "center_y":   115.0,
        "page":       1
    }

Confidence note
---------------
Surya provides recognition-level confidence scores (0–1) for each text line.
When a score is unavailable the field is set to ``1.0`` (documented below).

Surya API version support
--------------------------
Two Surya API generations are supported and detected at runtime:

* **v2** (surya ≥ 0.5) — ``DetectionPredictor`` / ``RecognitionPredictor``
* **v1** (surya < 0.5) — ``run_ocr()`` + explicit model loaders

If Surya cannot be imported and ``ENABLE_PADDLE_FALLBACK`` is ``True`` the
processor transparently delegates to the Tesseract ``OCRProcessor``.

Install
-------
::

    # CPU
    pip install surya-ocr

    # CUDA (replace cu121 with your CUDA version)
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    pip install surya-ocr
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

from src.config import (
    COMPARE_WITH_PADDLE,
    ENABLE_PADDLE_FALLBACK,
    LOG_DIR,
    LOG_FILE,
    OCR_LANGUAGE,
    OCR_OUTPUT_DIR,
    OCR_USE_GPU,
    PROCESSED_DIR,
)

# ── Types ─────────────────────────────────────────────────────────────────────

OCRRecord = dict[str, Any]
PageStats = dict[str, Any]

# ── Logging ───────────────────────────────────────────────────────────────────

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


# ── Surya API detection ───────────────────────────────────────────────────────

def _surya_api_version() -> str:
    """
    Return ``"v2"``, ``"v1"``, or ``"none"`` depending on which Surya
    API generation is installed.

    *v2* — ``surya.detection.DetectionPredictor`` (surya ≥ 0.5)
    *v1* — ``surya.ocr.run_ocr`` + segformer loaders  (surya < 0.5)
    """
    try:
        from surya.detection import DetectionPredictor      # noqa: F401
        from surya.recognition import RecognitionPredictor  # noqa: F401
        return "v2"
    except ImportError:
        pass
    try:
        from surya.ocr import run_ocr                       # noqa: F401
        return "v1"
    except ImportError:
        pass
    return "none"


def _device() -> str:
    """Return ``"cuda"`` if a CUDA GPU is available and requested, else ``"cpu"``."""
    if not OCR_USE_GPU:
        return "cpu"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ── Main class ────────────────────────────────────────────────────────────────

class SuryaOCRProcessor:
    """
    Batch OCR extraction pipeline for preprocessed P&ID images using Surya.

    Scans ``input_dir`` for ``*_processed.png`` files and writes per-page
    JSON, per-page text, master text, and summary artefacts to ``output_dir``.
    The output schema is identical to the Tesseract ``OCRProcessor`` so all
    downstream modules work without modification.

    Usage
    -----
    >>> processor = SuryaOCRProcessor()
    >>> processor.process_directory()
    """

    _SEPARATOR = "=" * 49

    def __init__(
        self,
        input_dir: Path = PROCESSED_DIR,
        output_dir: Path = OCR_OUTPUT_DIR,
        language: str = OCR_LANGUAGE,
        compare: bool = COMPARE_WITH_PADDLE,
        fallback: bool = ENABLE_PADDLE_FALLBACK,
    ) -> None:
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.language = language
        self.compare = compare
        self.fallback = fallback

        self._log = _get_logger()
        self._api: str = _surya_api_version()
        self._device: str = _device()

        # Model references — populated by initialize_model()
        self._det_predictor: Any = None
        self._rec_predictor: Any = None
        self._run_ocr_fn: Any = None          # v1 only

        # Run-level accumulators
        self._processed: list[str] = []
        self._failed: list[str] = []
        self._page_stats: list[PageStats] = []
        self._start_time: float = 0.0
        self._using_fallback: bool = False

    # ── Public API ────────────────────────────────────────────────────────────

    def initialize_model(self) -> None:
        """
        Load Surya detection and recognition models.

        Tries v2 API first, falls back to v1 API.  If neither is available
        and ``fallback`` is ``True``, delegates the entire run to the Tesseract
        ``OCRProcessor`` by raising ``_FallbackSignal``.

        Raises
        ------
        SystemExit
            When Surya is missing and fallback is disabled.
        """
        if self._api == "none":
            msg = (
                "surya-ocr is not installed.\n"
                "  Install with:  pip install surya-ocr\n"
                "  (requires torch — see module docstring for CUDA instructions)"
            )
            if self.fallback:
                print(f"\n⚠  Surya unavailable — falling back to Tesseract OCR")
                self._log.warning("Surya not installed; falling back to Tesseract")
                self._using_fallback = True
                return
            print(f"\n✗ {msg}")
            self._log.error(msg)
            raise SystemExit(1)

        try:
            if self._api == "v2":
                self._init_v2()
            else:
                self._init_v1()
            print(f"  Surya OCR ({self._api}) ready — device: {self._device}")
            self._log.info(
                "Surya OCR initialised — api=%s  device=%s  lang=%s",
                self._api, self._device, self.language,
            )
        except Exception as exc:  # noqa: BLE001
            if self.fallback:
                print(f"\n⚠  Surya init failed ({exc}) — falling back to Tesseract")
                self._log.warning("Surya init error: %s — switching to Tesseract", exc)
                self._using_fallback = True
            else:
                self._log.error("Surya init failed: %s", exc)
                raise SystemExit(1) from exc

    def process_directory(self) -> None:
        """
        Process every ``*_processed.png`` in ``input_dir``.

        If fallback mode is active the call is transparently delegated to
        the Tesseract ``OCRProcessor``.
        """
        self._print_header()
        self._start_time = time.perf_counter()
        self._log.info("Surya OCR started — scanning: %s", self.input_dir)

        if not self.input_dir.exists():
            print(f"\n✗ Processed directory not found: {self.input_dir}")
            self._log.error("Input dir missing: %s", self.input_dir)
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.initialize_model()

        if self._using_fallback:
            self._run_tesseract_fallback()
            return

        images = sorted(self.input_dir.glob("*_processed.png"))
        if not images:
            print(f"\n✗ No *_processed.png files found in {self.input_dir}")
            self._log.warning("No images found in %s", self.input_dir)
            return

        print(f"\nFound {len(images)} image{'s' if len(images) != 1 else ''}")
        print(f"Engine  : Surya OCR ({self._api})")
        print(f"Device  : {self._device}")

        master_blocks: list[tuple[str, list[str]]] = []
        comparison_data: list[dict] = []

        print("\nProcessing:")
        for img_path in images:
            records, text_lines = self.process_image(img_path)
            if records is not None:
                page_key = img_path.stem.replace("_processed", "")
                master_blocks.append((page_key, text_lines))

                if self.compare:
                    cmp = self._compare_with_tesseract(records, img_path)
                    cmp["page"] = page_key
                    comparison_data.append(cmp)

        self._save_master_text(master_blocks)
        self.generate_summary()

        if self.compare and comparison_data:
            self._save_comparison_report(comparison_data)
            print("  ✓ comparison_report.json")

        self.print_summary()

    def process_image(
        self, image_path: Path
    ) -> tuple[Optional[list[OCRRecord]], list[str]]:
        """
        Run Surya OCR on a single ``*_processed.png`` and save its artefacts.

        Parameters
        ----------
        image_path:
            Absolute path to the preprocessed image.

        Returns
        -------
        tuple
            ``(records, text_lines)`` on success; ``(None, [])`` on failure.
        """
        stem = image_path.stem.replace("_processed", "")

        try:
            records = self.extract_text(image_path)
        except Exception as exc:  # noqa: BLE001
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
            "max_confidence": round(max(confidences), 6) if confidences else 0.0,
            "min_confidence": round(min(confidences), 6) if confidences else 0.0,
            "json_file":      json_path.name,
            "text_file":      txt_path.name,
        }
        self._page_stats.append(stats)
        self._processed.append(image_path.name)

        print(f"✓ {image_path.name}")
        print(f"\n  OCR Results:")
        print(f"    Text Elements Found : {stats['total_elements']}")
        print(f"    Average Confidence  : {stats['avg_confidence']:.2f}")
        print(f"\n  Files Generated:")
        print(f"    ✓ {json_path.name}")
        print(f"    ✓ {txt_path.name}")

        self._log.info(
            "Surya OCR complete — %s  elements=%d  avg_conf=%.3f",
            image_path.name, stats["total_elements"], stats["avg_confidence"],
        )
        return records, text_lines

    def extract_text(self, image_path: Path) -> list[OCRRecord]:
        """
        Run Surya OCR on ``image_path`` and return standardised records.

        Each record contains: ``text``, ``confidence``, ``bbox`` (4-point
        polygon), ``center_x``, ``center_y``, ``page`` (1-based integer).

        Confidence is sourced directly from Surya's recognition output.
        When Surya does not expose a confidence value the field is set to
        ``1.0`` (Surya is high-accuracy and this is an acceptable default).

        Parameters
        ----------
        image_path:
            Path to the preprocessed PNG.

        Returns
        -------
        list[OCRRecord]
            Empty list when no text is detected.

        Raises
        ------
        OSError
            When the image file does not exist.
        """
        if not image_path.exists():
            raise OSError(f"Image not found: {image_path}")

        self._log.debug("Surya OCR — image: %s", image_path.name)

        from PIL import Image as PILImage
        pil_image = PILImage.open(image_path).convert("RGB")

        # Run OCR via the appropriate API
        if self._api == "v2":
            text_lines = self._ocr_v2(pil_image)
        else:
            text_lines = self._ocr_v1(pil_image)

        # Extract page number from filename (page_1 → 1)
        m = re.search(r"page_(\d+)", image_path.stem)
        page_number = int(m.group(1)) if m else 1

        return self.convert_to_standard_schema(text_lines, page_number)

    def convert_to_standard_schema(
        self,
        text_lines: list,
        page_number: int,
    ) -> list[OCRRecord]:
        """
        Convert Surya ``TextLine`` objects into the application's standard
        OCR record schema.

        The conversion handles two bbox representations:

        * ``polygon``  — list of 4 ``[x, y]`` points (used as-is).
        * ``bbox``     — ``[x1, y1, x2, y2]`` axis-aligned rectangle
          (expanded to 4 clockwise corner points).

        ``center_x`` and ``center_y`` are computed as the mean of the
        polygon coordinates so the values are always consistent.

        When ``confidence`` is not present on a ``TextLine`` the field is
        set to ``1.0``.  This is intentional: Surya produces high-quality
        results and a neutral default is preferable to a misleading zero.

        Parameters
        ----------
        text_lines:
            Raw Surya ``TextLine`` objects for one image.
        page_number:
            1-based page index stored in each record's ``page`` field.

        Returns
        -------
        list[OCRRecord]
            Records conforming to the application-wide OCR schema.
        """
        records: list[OCRRecord] = []

        for line in text_lines:
            text = ""
            # Handle both attribute-style (dataclass) and dict-style results
            if hasattr(line, "text"):
                text = (line.text or "").strip()
            elif isinstance(line, dict):
                text = line.get("text", "").strip()

            if not text:
                continue

            # Confidence — default 1.0 when unavailable (see docstring)
            conf = 1.0
            if hasattr(line, "confidence") and line.confidence is not None:
                conf = float(line.confidence)
            elif isinstance(line, dict) and "confidence" in line:
                conf = float(line["confidence"])

            # Bounding box — prefer polygon over axis-aligned bbox
            bbox: Optional[list[list[int]]] = None

            poly = getattr(line, "polygon", None) or (
                line.get("polygon") if isinstance(line, dict) else None
            )
            if poly and len(poly) >= 3:
                bbox = [[int(round(p[0])), int(round(p[1]))] for p in poly[:4]]

            if bbox is None:
                raw_bbox = getattr(line, "bbox", None) or (
                    line.get("bbox") if isinstance(line, dict) else None
                )
                if raw_bbox is not None and len(raw_bbox) == 4:
                    x1, y1, x2, y2 = (int(round(v)) for v in raw_bbox)
                    bbox = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

            if bbox is None:
                self._log.debug("No bbox for text %r — skipping", text)
                continue

            cx = sum(p[0] for p in bbox) / len(bbox)
            cy = sum(p[1] for p in bbox) / len(bbox)

            records.append({
                "text":       text,
                "confidence": round(conf, 6),
                "bbox":       bbox,
                "center_x":   round(cx, 2),
                "center_y":   round(cy, 2),
                "page":       page_number,
            })

        self._log.debug("Converted %d text lines → %d records", len(text_lines), len(records))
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
        """Write ``ocr_summary.json`` with engine name and aggregate stats."""
        elapsed = round(time.perf_counter() - self._start_time, 2)
        total = sum(s["total_elements"] for s in self._page_stats)
        avg_confs = [
            s["avg_confidence"]
            for s in self._page_stats
            if s["total_elements"] > 0
        ]

        summary = {
            "engine":                "SuryaOCR",
            "api_version":           self._api,
            "device":                self._device,
            "images_processed":      len(self._processed),
            "images_failed":         len(self._failed),
            "total_text_elements":   total,
            "average_confidence":    _safe_avg(avg_confs),
            "processing_time_seconds": elapsed,
            "pages":                 self._page_stats,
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
        avg_confs = [
            s["avg_confidence"]
            for s in self._page_stats
            if s["total_elements"] > 0
        ]

        print(f"\n{self._SEPARATOR}")
        print("OCR COMPLETED  (Surya)")
        print(self._SEPARATOR)

        print("\n─── Statistics ───────────────────────────────────")
        print(f"  Engine             : Surya OCR ({self._api})")
        print(f"  Device             : {self._device}")
        print(f"  Images Processed   : {len(self._processed)}")
        print(f"  Failures           : {len(self._failed)}")
        print(f"  Total Text Elements: {total}")
        print(f"  Average Confidence : {_safe_avg(avg_confs):.2f}")
        print(f"  Execution Time     : {elapsed}s")
        print(f"  Output Directory   : {self.output_dir}")
        print("──────────────────────────────────────────────────\n")

        self._log.info(
            "Surya OCR pipeline complete — processed=%d  failed=%d  elements=%d  elapsed=%.2fs",
            len(self._processed), len(self._failed), total, elapsed,
        )

    # ── Surya v2 (≥ 0.5) ──────────────────────────────────────────────────────

    def _init_v2(self) -> None:
        import inspect
        from surya.detection import DetectionPredictor    # type: ignore[import]
        from surya.recognition import RecognitionPredictor  # type: ignore[import]

        # Newer Surya builds removed the `device` constructor argument — the
        # device is now set via TORCH_DEVICE env-var or surya.settings.
        # Inspect the signature at runtime so we support both old and new builds.
        det_params = inspect.signature(DetectionPredictor.__init__).parameters
        rec_params = inspect.signature(RecognitionPredictor.__init__).parameters

        if self._device != "cpu":
            import os
            os.environ.setdefault("TORCH_DEVICE", self._device)

        self._det_predictor = (
            DetectionPredictor(device=self._device)
            if "device" in det_params
            else DetectionPredictor()
        )
        self._rec_predictor = (
            RecognitionPredictor(device=self._device)
            if "device" in rec_params
            else RecognitionPredictor()
        )

    def _ocr_v2(self, pil_image: Any) -> list:
        results = self._rec_predictor(
            [pil_image],
            [[self.language]],
            self._det_predictor,
        )
        if not results or results[0] is None:
            return []
        return getattr(results[0], "text_lines", []) or []

    # ── Surya v1 (< 0.5) ──────────────────────────────────────────────────────

    def _init_v1(self) -> None:
        from surya.ocr import run_ocr                                               # type: ignore[import]
        from surya.model.detection.segformer import load_model as ldm               # type: ignore[import]
        from surya.model.detection.segformer import load_processor as ldp           # type: ignore[import]
        from surya.model.recognition.model import load_model as lrm                 # type: ignore[import]
        from surya.model.recognition.processor import load_processor as lrp         # type: ignore[import]

        self._run_ocr_fn = run_ocr
        det_proc  = ldp()
        det_model = ldm(device=self._device)
        rec_model = lrm(device=self._device)
        rec_proc  = lrp()

        self._det_predictor = (det_model, det_proc)
        self._rec_predictor = (rec_model, rec_proc)

    def _ocr_v1(self, pil_image: Any) -> list:
        det_model, det_proc = self._det_predictor
        rec_model, rec_proc = self._rec_predictor
        results = self._run_ocr_fn(
            [pil_image],
            [[self.language]],
            det_model, det_proc,
            rec_model, rec_proc,
        )
        if not results or results[0] is None:
            return []
        return getattr(results[0], "text_lines", []) or []

    # ── Tesseract fallback ─────────────────────────────────────────────────────

    def _run_tesseract_fallback(self) -> None:
        """Delegate the entire run to the Tesseract OCRProcessor."""
        from src.ocr_processor import OCRProcessor  # type: ignore[import]
        from src.config import TESSERACT_LANGUAGE
        tess = OCRProcessor(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            language=TESSERACT_LANGUAGE,   # "eng", not the Surya "en"
        )
        tess.process_directory()

    # ── Comparison mode ────────────────────────────────────────────────────────

    def _compare_with_tesseract(
        self,
        surya_records: list[OCRRecord],
        image_path: Path,
    ) -> dict:
        """
        Run Tesseract on the same image and compute overlap statistics.

        Returns a dict with ``surya_count``, ``tesseract_count``,
        ``shared_text``, ``unique_to_surya``, ``unique_to_tesseract``.
        """
        try:
            from src.ocr_processor import OCRProcessor  # type: ignore[import]
            tess = OCRProcessor(input_dir=self.input_dir, output_dir=self.output_dir)
            tess.initialize_ocr()
            tess_records = tess.extract_text(image_path)
        except Exception as exc:  # noqa: BLE001
            self._log.warning("Comparison Tesseract run failed: %s", exc)
            return {"error": str(exc)}

        surya_set = {r["text"].strip().upper() for r in surya_records if r["text"].strip()}
        tess_set  = {r["text"].strip().upper() for r in tess_records  if r["text"].strip()}

        return {
            "surya_count":         len(surya_set),
            "tesseract_count":     len(tess_set),
            "shared_text":         len(surya_set & tess_set),
            "unique_to_surya":     len(surya_set - tess_set),
            "unique_to_tesseract": len(tess_set - surya_set),
        }

    def _save_comparison_report(self, data: list[dict]) -> None:
        out = self.output_dir / "comparison_report.json"
        try:
            out.write_text(
                json.dumps({"pages": data}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log.info("Comparison report saved: %s", out.name)
        except OSError as exc:
            self._log.error("Comparison report write failed: %s", exc)

    # ── Shared helpers ─────────────────────────────────────────────────────────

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
        print("P&ID OCR EXTRACTION  (Surya)")
        print(self._SEPARATOR)


# ── Utility ───────────────────────────────────────────────────────────────────

def _safe_avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
