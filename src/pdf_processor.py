"""
PDF processor for high-resolution P&ID image extraction.

Uses PyMuPDF (fitz) to render each page of a PDF at 300+ DPI and save
the result as a PNG file ready for downstream OCR and AI analysis.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

from src.config import (
    IMAGE_DIR,
    IMAGE_FORMAT,
    IMAGE_PREFIX,
    LOG_DIR,
    LOG_FILE,
    OUTPUT_DIR,
    PDF_PATH,
    RENDER_SCALE,
)


def _setup_logger() -> logging.Logger:
    """Configure and return the module-level logger."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("pid_extractor")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s  [%(levelname)-8s]  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler — full debug detail
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler — warnings and above only (progress printed separately)
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


class PDFProcessor:
    """
    Converts every page of a P&ID PDF into a high-resolution PNG image.

    Usage
    -----
    >>> processor = PDFProcessor()
    >>> processor.extract_pages()
    """

    _SEPARATOR = "=" * 49

    def __init__(
        self,
        pdf_path: Path = PDF_PATH,
        image_dir: Path = IMAGE_DIR,
        output_dir: Path = OUTPUT_DIR,
        log_dir: Path = LOG_DIR,
        render_scale: float = RENDER_SCALE,
    ) -> None:
        self.pdf_path = pdf_path
        self.image_dir = image_dir
        self.output_dir = output_dir
        self.log_dir = log_dir
        self.render_scale = render_scale

        self._doc: Optional[fitz.Document] = None
        self._images_saved: list[Path] = []
        self._start_time: float = 0.0

        self._log = _setup_logger()

    # ── Public API ────────────────────────────────────────────────────────────

    def extract_pages(self) -> None:
        """
        Full pipeline: validate → create dirs → render pages → summary.

        Raises
        ------
        SystemExit
            If the PDF cannot be opened or is invalid.
        """
        self._print_header()
        self._start_time = time.perf_counter()

        self._log.info("Extraction started — PDF: %s", self.pdf_path.name)

        self.create_directories()
        self.validate_pdf()
        self._render_pages()
        self.print_summary()

    def validate_pdf(self) -> None:
        """
        Open and validate the PDF file.

        Checks existence, read permissions, and structural integrity via
        PyMuPDF. Sets ``self._doc`` on success; exits the process on failure.
        """
        print("\nLoading PDF...")

        if not self.pdf_path.exists():
            self._abort(f"✗ File not found: {self.pdf_path}")

        if not self.pdf_path.is_file():
            self._abort(f"✗ Path is not a file: {self.pdf_path}")

        try:
            doc = fitz.open(self.pdf_path)
        except fitz.FileNotFoundError:
            self._abort(f"✗ File not found by PyMuPDF: {self.pdf_path}")
        except fitz.FileDataError as exc:
            self._abort(f"✗ Corrupted PDF: {exc}")
        except PermissionError:
            self._abort(f"✗ Permission denied: {self.pdf_path}")
        except Exception as exc:  # noqa: BLE001
            self._abort(f"✗ Unexpected error opening PDF: {exc}")

        if doc.page_count == 0:
            doc.close()
            self._abort("✗ PDF contains no pages.")

        self._doc = doc
        print("✓ PDF Loaded")
        print(f"\nTotal Pages: {self._doc.page_count}")

        self._log.info(
            "PDF validated — pages: %d, path: %s",
            self._doc.page_count,
            self.pdf_path,
        )

    def create_directories(self) -> None:
        """Create output/, output/images/, and output/logs/ if absent."""
        for directory in (self.output_dir, self.image_dir, self.log_dir):
            directory.mkdir(parents=True, exist_ok=True)
            self._log.debug("Directory ready: %s", directory)

    def print_summary(self) -> None:
        """Print a structured summary of the extraction run to stdout."""
        elapsed = time.perf_counter() - self._start_time

        print(f"\n{self._SEPARATOR}")
        print("PROCESS COMPLETED")
        print(self._SEPARATOR)
        print(f"\nTotal Images Generated: {len(self._images_saved)}")

        print("\n─── Statistics ───────────────────────────────────")
        print(f"  PDF Name      : {self.pdf_path.name}")
        page_count = self._doc.page_count if self._doc else 0
        print(f"  Page Count    : {page_count}")
        print(f"  Images Saved  : {len(self._images_saved)}")
        print(f"  Execution Time: {elapsed:.2f}s")
        print(f"  Output Folder : {self.image_dir}")
        print("──────────────────────────────────────────────────\n")

        self._log.info(
            "Extraction complete — %d image(s) in %.2fs",
            len(self._images_saved),
            elapsed,
        )

        if self._doc:
            self._doc.close()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _render_pages(self) -> None:
        """Render every PDF page to a PNG file."""
        matrix = fitz.Matrix(self.render_scale, self.render_scale)

        for page_index in range(self._doc.page_count):
            page_number = page_index + 1
            print(f"\nProcessing Page {page_number}...")

            out_path = self.image_dir / f"{IMAGE_PREFIX}_{page_number}.{IMAGE_FORMAT}"

            try:
                page = self._doc.load_page(page_index)
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                pixmap.save(str(out_path))

                self._images_saved.append(out_path)
                print(f"✓ Saved: {out_path}")
                self._log.info("Page %d → %s", page_number, out_path)

            except Exception as exc:  # noqa: BLE001
                msg = f"Failed to render page {page_number}: {exc}"
                print(f"✗ {msg}")
                self._log.error(msg)

    def _print_header(self) -> None:
        print(f"\n{self._SEPARATOR}")
        print("P&ID PDF IMAGE EXTRACTION")
        print(self._SEPARATOR)

    def _abort(self, message: str) -> None:
        """Log and print an error message, then exit with code 1."""
        print(f"\n{message}")
        self._log.error(message)
        raise SystemExit(1)
