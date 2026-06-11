"""
Entry point for P&ID instrument tag extraction (Phase 4).

Run
---
    python extract_tags.py
"""

import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.tag_extractor import TagExtractor


def main() -> None:
    extractor = TagExtractor()
    extractor.process_directory()


if __name__ == "__main__":
    main()
