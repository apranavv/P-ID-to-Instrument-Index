"""
OCR extraction pipeline for preprocessed P&ID images using Tesseract.

Runs pytesseract over every ``*_processed.png`` in the processed directory
and writes three artefacts per page plus a consolidated master text file
and a JSON summary report.

Output artefacts
----------------
  output/ocr/page_N_ocr.json       — structured detections (text + conf + bbox)
  output/ocr/page_N_text.txt       — plain text, one token per line
  output/ocr/all_pages_text.txt    — all pages concatenated with section headers
  output/ocr/ocr_summary.json      — aggregate run statistics
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

import pytesseract
from PIL import Image

from src.config import (
    LOG_DIR,
    LOG_FILE,
    OCR_OUTPUT_DIR,
    OCR_PSM,
    PROCESSED_DIR,
    TESSERACT_CMD,
    TESSERACT_LANGUAGE as OCR_LANGUAGE,   # Tesseract uses "eng", not Surya's "en"
)

# Structured type aliases
OCRRecord = dict[str, Any]   # {"text": str, "confidence": float, "bbox": list}
PageStats = dict[str, Any]   # per-page statistics block


def _get_logger() -> logging.Logger:
    """Return the shared project logger, registering a file handler if absent."""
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


class OCRProcessor:
    """
    Batch OCR extraction pipeline for preprocessed P&ID images.

    Uses pytesseract (Tesseract 5.x backend) — works on any Python version
    including 3.14+.  Scans ``input_dir`` for ``*_processed.png`` files and
    writes structured JSON, plain-text, and summary artefacts to ``output_dir``.

    Usage
    -----
    >>> processor = OCRProcessor()
    >>> processor.process_directory()
    """

    _SEPARATOR = "=" * 49

    def __init__(
        self,
        input_dir: Path = PROCESSED_DIR,
        output_dir: Path = OCR_OUTPUT_DIR,
        language: str = OCR_LANGUAGE,
        psm: int = OCR_PSM,
        tesseract_cmd: str = TESSERACT_CMD,
    ) -> None:
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.language = language
        self.psm = psm
        self.tesseract_cmd = tesseract_cmd

        self._log = _get_logger()

        self._processed: list[str] = []
        self._failed: list[str] = []
        self._page_stats: list[PageStats] = []
        self._start_time: float = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def initialize_ocr(self) -> None:
        """
        Configure pytesseract and verify the Tesseract binary is reachable.

        Sets ``pytesseract.pytesseract.tesseract_cmd`` to ``self.tesseract_cmd``
        and calls ``get_tesseract_version()`` to confirm the binary works.

        Raises ``SystemExit`` when the binary is missing or unexecutable.
        """
        pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

        try:
            version = pytesseract.get_tesseract_version()
            print(f"  Tesseract {version} ready")
            self._log.info("Tesseract %s initialised — cmd: %s", version, self.tesseract_cmd)
        except pytesseract.TesseractNotFoundError:
            self._abort(
                f"Tesseract binary not found at:\n"
                f"  {self.tesseract_cmd}\n\n"
                f"  Install Tesseract 5.x for Windows:\n"
                f"  https://github.com/UB-Mannheim/tesseract/wiki\n"
                f"  Then re-run:  python run_ocr.py"
            )
        except Exception as exc:  # noqa: BLE001
            self._abort(f"Tesseract initialisation failed: {exc}")

    def process_directory(self) -> None:
        """
        Process every ``*_processed.png`` image in ``input_dir``.

        Creates ``output_dir`` if absent, verifies the Tesseract binary once,
        then iterates images in sorted order.  Writes a master text file and
        summary report after all pages complete.
        """
        self._print_header()
        self._start_time = time.perf_counter()
        self._log.info("OCR started — scanning: %s", self.input_dir)

        if not self.input_dir.exists():
            self._abort(f"Processed directory not found: {self.input_dir}")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(self.input_dir.glob("*_processed.png"))

        if not images:
            msg = f"No *_processed.png files found in {self.input_dir}"
            print(f"\n✗ {msg}")
            self._log.warning(msg)
            return

        print(f"\nFound {len(images)} image{'s' if len(images) != 1 else ''}")
        self.initialize_ocr()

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
        Run the full OCR pipeline on a single ``*_processed.png``.

        Parameters
        ----------
        image_path:
            Absolute path to the source image.

        Returns
        -------
        tuple
            ``(records, text_lines)`` on success; ``(None, [])`` on failure.
        """
        stem = image_path.stem.replace("_processed", "")   # "page_1"

        try:
            records = self.extract_text(image_path)
        except Exception as exc:  # noqa: BLE001
            self._record_failure(image_path.name, str(exc))
            return None, []

        text_lines = [r["text"] for r in records]
        confidences = [r["confidence"] for r in records]

        json_path = self.output_dir / f"{stem}_ocr.json"
        txt_path = self.output_dir / f"{stem}_text.txt"

        try:
            self.save_json(records, json_path)
            self.save_text(text_lines, txt_path)
        except OSError as exc:
            self._record_failure(image_path.name, f"Save failed: {exc}")
            return None, []

        stats: PageStats = {
            "page": stem,
            "image": image_path.name,
            "total_elements": len(records),
            "avg_confidence": _safe_avg(confidences),
            "max_confidence": round(max(confidences), 2) if confidences else 0.0,
            "min_confidence": round(min(confidences), 2) if confidences else 0.0,
            "json_file": json_path.name,
            "text_file": txt_path.name,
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
            "OCR complete — %s  elements=%d  avg_conf=%.3f",
            image_path.name,
            stats["total_elements"],
            stats["avg_confidence"],
        )
        return records, text_lines

    def extract_text(self, image_path: Path) -> list[OCRRecord]:
        """
        Run Tesseract on ``image_path`` and return structured OCR records.

        Uses ``image_to_data()`` which returns per-word bounding boxes and
        confidence scores alongside the recognised text.  Words with an empty
        text field or confidence < 0 (layout tokens) are silently skipped.

        Parameters
        ----------
        image_path:
            Path to the preprocessed PNG to analyse.

        Returns
        -------
        list[OCRRecord]
            One dict per detected word with keys ``text``, ``confidence``,
            and ``bbox`` (``[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]``).

        Raises
        ------
        OSError
            When the image file does not exist.
        """
        if not image_path.exists():
            raise OSError(f"Image not found: {image_path}")

        self._log.debug("Running Tesseract on: %s", image_path.name)

        image = Image.open(image_path)
        config = f"--psm {self.psm} --oem 3"

        data = pytesseract.image_to_data(
            image,
            lang=self.language,
            config=config,
            output_type=pytesseract.Output.DICT,
        )

        records: list[OCRRecord] = []
        n_boxes = len(data["text"])

        for i in range(n_boxes):
            raw_text: str = data["text"][i].strip()
            conf: float = float(data["conf"][i])

            # Skip layout tokens (conf == -1) and empty strings
            if conf < 0 or not raw_text:
                continue

            x: int = int(data["left"][i])
            y: int = int(data["top"][i])
            w: int = int(data["width"][i])
            h: int = int(data["height"][i])

            # Convert bounding box to 4-point polygon for JSON consistency
            bbox = [
                [x,     y    ],
                [x + w, y    ],
                [x + w, y + h],
                [x,     y + h],
            ]

            records.append({
                "text":       raw_text,
                "confidence": round(conf / 100.0, 6),   # normalise 0-100 → 0.0-1.0
                "bbox":       bbox,
            })

        self._log.debug(
            "Extracted %d records from %s", len(records), image_path.name
        )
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
        """
        Aggregate per-page statistics and write ``ocr_summary.json``.

        The top-level object contains cross-page totals; ``pages`` lists
        the per-page ``PageStats`` dicts for downstream consumers.
        """
        elapsed = round(time.perf_counter() - self._start_time, 2)
        total_elements = sum(s["total_elements"] for s in self._page_stats)
        avg_confs = [
            s["avg_confidence"]
            for s in self._page_stats
            if s["total_elements"] > 0
        ]

        summary = {
            "images_processed": len(self._processed),
            "images_failed": len(self._failed),
            "total_text_elements": total_elements,
            "average_confidence": _safe_avg(avg_confs),
            "execution_time_seconds": elapsed,
            "pages": self._page_stats,
        }

        out_path = self.output_dir / "ocr_summary.json"
        try:
            out_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log.info("Summary report saved: %s", out_path.name)
        except OSError as exc:
            self._log.error("Failed to write summary: %s", exc)

    def print_summary(self) -> None:
        """Print the final extraction summary to stdout."""
        elapsed = round(time.perf_counter() - self._start_time, 2)
        total_elements = sum(s["total_elements"] for s in self._page_stats)
        avg_confs = [
            s["avg_confidence"]
            for s in self._page_stats
            if s["total_elements"] > 0
        ]

        print(f"\n{self._SEPARATOR}")
        print("OCR COMPLETED")
        print(self._SEPARATOR)

        print("\n─── Statistics ───────────────────────────────────")
        print(f"  Images Processed   : {len(self._processed)}")
        print(f"  Failures           : {len(self._failed)}")
        print(f"  Total Text Elements: {total_elements}")
        print(f"  Average Confidence : {_safe_avg(avg_confs):.2f}")
        print(f"  Execution Time     : {elapsed}s")
        print(f"  Output Directory   : {self.output_dir}")
        print("──────────────────────────────────────────────────\n")

        self._log.info(
            "OCR pipeline complete — processed=%d  failed=%d  elements=%d  elapsed=%.2fs",
            len(self._processed),
            len(self._failed),
            total_elements,
            elapsed,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _save_master_text(self, blocks: list[tuple[str, list[str]]]) -> None:
        """Combine all page texts into ``all_pages_text.txt``."""
        lines: list[str] = []
        for page_key, text_lines in blocks:
            num = page_key.replace("page_", "")
            lines.append(f"===== PAGE {num} =====\n")
            lines.extend(text_lines)
            lines.append("")

        out_path = self.output_dir / "all_pages_text.txt"
        try:
            out_path.write_text("\n".join(lines), encoding="utf-8")
            self._log.info("Master text saved: %s", out_path.name)
        except OSError as exc:
            self._log.error("Failed to write master text file: %s", exc)

    def _record_failure(self, filename: str, reason: str) -> None:
        msg = f"✗ {filename} — {reason}"
        print(f"  {msg}")
        self._log.error(msg)
        self._failed.append(filename)

    def _print_header(self) -> None:
        print(f"\n{self._SEPARATOR}")
        print("P&ID OCR EXTRACTION")
        print(self._SEPARATOR)

    def _abort(self, message: str) -> None:
        print(f"\n✗ {message}")
        self._log.error(message)
        raise SystemExit(1)


# ── Module-level utility ──────────────────────────────────────────────────────

def _safe_avg(values: list[float]) -> float:
    """Return the mean of ``values``, or 0.0 for an empty list."""
    return round(sum(values) / len(values), 4) if values else 0.0
