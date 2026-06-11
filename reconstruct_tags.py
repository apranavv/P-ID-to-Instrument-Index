"""
Entry point for P&ID OCR tag reconstruction (Phase 4 — revised).

Run
---
    python reconstruct_tags.py
"""
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.tag_reconstructor import TagReconstructor


def main() -> None:
    reconstructor = TagReconstructor()
    reconstructor.process_directory()


if __name__ == "__main__":
    main()
