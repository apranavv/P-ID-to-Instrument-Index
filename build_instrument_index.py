"""
Entry point for P&ID spatial relationship extraction and instrument index
generation (Phase 5).

Run
---
    python build_instrument_index.py
"""

import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.relationship_extractor import RelationshipExtractor


def main() -> None:
    extractor = RelationshipExtractor()
    extractor.process_directory()


if __name__ == "__main__":
    main()
