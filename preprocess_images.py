"""
Entry point for P&ID image preprocessing (Phase 2.2).

Run
---
    python preprocess_images.py
"""

import sys

# Ensure Unicode symbols (✓ ✗) render correctly on Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.image_preprocessor import ImagePreprocessor


def main() -> None:
    preprocessor = ImagePreprocessor()
    preprocessor.process_directory()


if __name__ == "__main__":
    main()
