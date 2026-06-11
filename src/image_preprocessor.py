"""
Image preprocessing pipeline for OCR-ready P&ID drawings.

Converts high-resolution PNG pages (output of Phase 2.1) into three
thresholded variants and a final morphologically-cleaned image that is
optimised for downstream OCR and AI instrument-tag detection.

Outputs per input image
-----------------------
  page_N_threshold.png  — global binary threshold  (Version A)
  page_N_adaptive.png   — adaptive Gaussian threshold  (Version B)
  page_N_processed.png  — adaptive + morphological cleanup  (Version C / OCR)
"""

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.config import (
    ADAPTIVE_BLOCK_SIZE,
    ADAPTIVE_C,
    BINARY_THRESHOLD,
    IMAGE_DIR,
    LOG_DIR,
    LOG_FILE,
    MORPH_KERNEL_SIZE,
    PROCESSED_DIR,
)


def _get_logger() -> logging.Logger:
    """Return the shared logger, adding a file handler if needed."""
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


class ImagePreprocessor:
    """
    Batch image preprocessing pipeline for P&ID OCR preparation.

    Usage
    -----
    >>> preprocessor = ImagePreprocessor()
    >>> preprocessor.process_directory()
    """

    _SEPARATOR = "=" * 49

    def __init__(
        self,
        input_dir: Path = IMAGE_DIR,
        output_dir: Path = PROCESSED_DIR,
        binary_threshold: int = BINARY_THRESHOLD,
        adaptive_block_size: int = ADAPTIVE_BLOCK_SIZE,
        adaptive_c: int = ADAPTIVE_C,
        morph_kernel_size: tuple[int, int] = MORPH_KERNEL_SIZE,
    ) -> None:
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.binary_threshold = binary_threshold
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c
        self.morph_kernel_size = morph_kernel_size

        self._log = _get_logger()
        self._processed: list[str] = []
        self._failed: list[str] = []
        self._generated: list[str] = []
        self._start_time: float = 0.0

        # Per-image working state reset by process_image()
        self._gray: Optional[np.ndarray] = None
        self._equalized: Optional[np.ndarray] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def process_directory(self) -> None:
        """
        Process every PNG in ``input_dir`` through the full pipeline.

        Creates ``output_dir`` if absent, then iterates all ``*.png`` files
        in ``input_dir``, running :meth:`process_image` on each one.
        """
        self._print_header()
        self._start_time = time.perf_counter()
        self._log.info("Preprocessing started — input: %s", self.input_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        png_files = sorted(self.input_dir.glob("*.png"))

        if not png_files:
            msg = f"No PNG files found in {self.input_dir}"
            print(f"\n✗ {msg}")
            self._log.warning(msg)
            return

        print(f"\nFound {len(png_files)} image{'s' if len(png_files) != 1 else ''}")
        print("\nProcessing:")

        for path in png_files:
            self.process_image(path)

        self.print_summary()

    def process_image(self, image_path: Path) -> bool:
        """
        Run the full preprocessing pipeline on a single image.

        Parameters
        ----------
        image_path:
            Absolute path to the source PNG.

        Returns
        -------
        bool
            ``True`` on success, ``False`` if loading or any save fails.
        """
        self._gray = None
        self._equalized = None

        stem = image_path.stem  # e.g. "page_1"

        try:
            if not self.load_image(image_path):
                self._failed.append(image_path.name)
                return False

            self.enhance_contrast()

            threshold_path = self.output_dir / f"{stem}_threshold.png"
            adaptive_path = self.output_dir / f"{stem}_adaptive.png"
            processed_path = self.output_dir / f"{stem}_processed.png"

            self.apply_threshold(threshold_path)
            self.apply_adaptive_threshold(adaptive_path)
            self.cleanup_noise(processed_path)

            self._processed.append(image_path.name)
            print(f"✓ {image_path.name}")
            self._log.info("Completed: %s", image_path.name)
            return True

        except PermissionError as exc:
            self._record_failure(image_path.name, f"Permission denied: {exc}")
        except Exception as exc:  # noqa: BLE001
            self._record_failure(image_path.name, str(exc))

        return False

    def load_image(self, image_path: Path) -> bool:
        """
        Load ``image_path`` as an 8-bit grayscale array.

        Returns ``False`` and logs an error when the file is missing,
        unreadable, or OpenCV returns ``None`` (corrupted data).
        """
        if not image_path.exists():
            self._record_failure(image_path.name, "File not found")
            return False

        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            self._record_failure(image_path.name, "OpenCV could not decode image")
            return False

        self._gray = img
        self._log.debug("Loaded: %s  shape=%s", image_path.name, img.shape)
        return True

    def enhance_contrast(self) -> None:
        """
        Apply histogram equalisation to ``self._gray``.

        Redistributes pixel intensities across the full 0–255 range,
        darkening faded CAD text and improving tag legibility.
        Stores result in ``self._equalized``.
        """
        self._equalized = cv2.equalizeHist(self._gray)
        self._log.debug("Histogram equalisation applied")

    def apply_threshold(self, out_path: Path) -> None:
        """
        Apply a global binary threshold to the equalised image and save.

        Pixels above ``binary_threshold`` become white (255); all others
        become black (0).  Result saved to ``out_path``.
        """
        _, thresh = cv2.threshold(
            self._equalized,
            self.binary_threshold,
            255,
            cv2.THRESH_BINARY,
        )
        self._save(thresh, out_path, "threshold")

    def apply_adaptive_threshold(self, out_path: Path) -> None:
        """
        Apply adaptive Gaussian thresholding to the equalised image and save.

        Uses a local neighbourhood (``adaptive_block_size`` × ``adaptive_block_size``)
        so the threshold adapts to illumination variation across the drawing.
        Result saved to ``out_path``.
        """
        adaptive = cv2.adaptiveThreshold(
            self._equalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            self.adaptive_block_size,
            self.adaptive_c,
        )
        self._save(adaptive, out_path, "adaptive")

    def cleanup_noise(self, out_path: Path) -> None:
        """
        Apply morphological opening to the adaptive image and save.

        Opening (erosion followed by dilation) removes small noise blobs
        while preserving the shape and connectivity of text strokes.
        Result is the recommended input for OCR and saved to ``out_path``.
        """
        # Re-run adaptive threshold on a clean equalized copy
        adaptive = cv2.adaptiveThreshold(
            self._equalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            self.adaptive_block_size,
            self.adaptive_c,
        )

        kernel = np.ones(self.morph_kernel_size, np.uint8)
        cleaned = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, kernel)
        self._save(cleaned, out_path, "processed (OCR-ready)")

    def print_summary(self) -> None:
        """Print a formatted summary of the preprocessing run to stdout."""
        elapsed = time.perf_counter() - self._start_time

        print(f"\n{self._SEPARATOR}")
        print("PREPROCESSING COMPLETED")
        print(self._SEPARATOR)

        print(f"\nImages Processed: {len(self._processed)}")

        if self._generated:
            print("\nGenerated:")
            for name in self._generated:
                print(f"  - {name}")

        print("\n─── Statistics ───────────────────────────────────")
        print(f"  Total Images   : {len(self._processed) + len(self._failed)}")
        print(f"  Success        : {len(self._processed)}")
        print(f"  Failures       : {len(self._failed)}")
        print(f"  Processing Time: {elapsed:.2f}s")
        print(f"  Output Dir     : {self.output_dir}")
        print("──────────────────────────────────────────────────\n")

        self._log.info(
            "Preprocessing complete — success: %d  failures: %d  elapsed: %.2fs",
            len(self._processed),
            len(self._failed),
            elapsed,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _save(self, image: np.ndarray, path: Path, label: str) -> None:
        """Write ``image`` to ``path`` and record the filename."""
        ok = cv2.imwrite(str(path), image)
        if not ok:
            raise OSError(f"cv2.imwrite failed for {path}")
        self._generated.append(path.name)
        self._log.info("Saved %s image: %s", label, path.name)

    def _record_failure(self, filename: str, reason: str) -> None:
        """Log a failure and add ``filename`` to the failures list."""
        msg = f"✗ {filename} — {reason}"
        print(f"  {msg}")
        self._log.error(msg)
        self._failed.append(filename)

    def _print_header(self) -> None:
        print(f"\n{self._SEPARATOR}")
        print("P&ID IMAGE PREPROCESSING")
        print(self._SEPARATOR)
