"""
Entry point for P&ID PDF → High-Resolution PNG extraction.

Run
---
    python extract_pdf.py
"""

from src.pdf_processor import PDFProcessor


def main() -> None:
    processor = PDFProcessor()
    processor.extract_pages()


if __name__ == "__main__":
    main()
