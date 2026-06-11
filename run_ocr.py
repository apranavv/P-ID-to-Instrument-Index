"""
Entry point for P&ID OCR extraction (Phase 3).

The OCR engine is selected by ``OCR_ENGINE`` in ``src/config.py``:

    "surya"     → SuryaOCRProcessor  (default)
    "tesseract" → OCRProcessor       (Tesseract / pytesseract)

All processors produce the same output schema so downstream modules
(tag_reconstructor, relationship_extractor, …) work without changes.

Run
---
    python run_ocr.py
"""

import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.config import OCR_ENGINE


def _build_processor():
    engine = OCR_ENGINE.strip().lower()

    if engine == "openai":
        from src.openai_ocr_processor import OpenAIOCRProcessor
        return OpenAIOCRProcessor()

    if engine == "gemini":
        from src.gemini_ocr_processor import GeminiOCRProcessor
        return GeminiOCRProcessor()

    if engine == "surya":
        from src.surya_ocr_processor import SuryaOCRProcessor
        return SuryaOCRProcessor()

    if engine == "tesseract":
        from src.ocr_processor import OCRProcessor
        return OCRProcessor()

    # Unknown value — warn and fall back to Tesseract
    print(f"⚠  Unknown OCR_ENGINE={OCR_ENGINE!r} — falling back to Tesseract")
    from src.ocr_processor import OCRProcessor
    return OCRProcessor()


def main() -> None:
    processor = _build_processor()
    processor.process_directory()


if __name__ == "__main__":
    main()
