"""
Instrument tag extraction pipeline for P&ID OCR text.

Reads ``*_text.txt`` files produced by Phase 3, cleans OCR artefacts,
applies regex + ISA-5.1 validation to extract instrument tags, deduplicates,
and exports structured JSON and Excel outputs.

Pipeline
--------
  OCR text files
      ↓ load_ocr_files()
  Raw text
      ↓ clean_text()
  Normalised text
      ↓ extract_tags()
  Raw candidates  (prefix, number)
      ↓ validate_tags()
  ISA-validated candidates
      ↓ classify_tags()
  TagRecord list  (with category)
      ↓ remove_duplicates()
  Deduplicated TagRecord list
      ↓ export_json() + export_excel() + generate_summary()
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import TypedDict

import pandas as pd

from src.config import (
    LOG_DIR,
    LOG_FILE,
    OCR_OUTPUT_DIR,
    TAG_OUTPUT_DIR,
    VALID_PREFIXES,
)


# ── Types ─────────────────────────────────────────────────────────────────────

class TagRecord(TypedDict):
    tag: str
    prefix: str
    number: str
    category: str
    occurrences: int


# ── Module-level constants ────────────────────────────────────────────────────

# First-letter → human-readable instrument category
_CATEGORY_MAP: dict[str, str] = {
    "P": "Pressure",
    "F": "Flow",
    "L": "Level",
    "T": "Temperature",
    "A": "Analysis",
    "Z": "Position",
    "C": "Control",
    "S": "Switch / Speed",
    "H": "Hand / High",
    "V": "Valve / Vibration",
    "X": "Unclassified",
}

# Pre-compiled patterns — ordered from most-specific to least-specific.
# Group 1 = prefix letters, Group 2 = numeric suffix.
_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b([A-Z]{1,5})-(\d{1,6})\b"),       # PIT-0724  (hyphenated)
    re.compile(r"\b([A-Z]{1,5})\s{1,3}(\d{2,6})\b"), # PIT 0724  (space, ≥2 digits)
    re.compile(r"\b([A-Z]{1,5})(\d{2,6})\b"),         # PIT0724   (fused,  ≥2 digits)
]

# Quick O/0 fix: OCR often swaps capital-O and zero inside numbers
_O_TO_ZERO = re.compile(r"(?<=\d)O|O(?=\d)")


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


# ── Main class ────────────────────────────────────────────────────────────────

class TagExtractor:
    """
    Extracts, validates, classifies, and exports P&ID instrument tags.

    Reads every ``*_text.txt`` in ``ocr_dir``, applies a multi-pass regex
    pipeline with ISA-5.1 prefix validation, deduplicates results, and
    writes JSON, Excel, and summary artefacts to ``output_dir``.

    Usage
    -----
    >>> extractor = TagExtractor()
    >>> extractor.process_directory()
    """

    _SEPARATOR = "=" * 49

    def __init__(
        self,
        ocr_dir: Path = OCR_OUTPUT_DIR,
        output_dir: Path = TAG_OUTPUT_DIR,
        valid_prefixes: list[str] = VALID_PREFIXES,
    ) -> None:
        self.ocr_dir = ocr_dir
        self.output_dir = output_dir
        self.valid_prefixes = valid_prefixes

        # Build a frozenset for O(1) membership tests
        self._prefix_set: frozenset[str] = frozenset(valid_prefixes)

        self._log = _get_logger()
        self._start_time: float = 0.0
        self._files_read: int = 0
        self._final_tags: list[TagRecord] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def process_directory(self) -> None:
        """
        Run the full extraction pipeline on all OCR text files.

        Steps: load → clean → extract → validate → classify →
        deduplicate → export JSON → export Excel → generate summary →
        print summary.
        """
        self._print_header()
        self._start_time = time.perf_counter()
        self._log.info("Tag extraction started — ocr_dir: %s", self.ocr_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        files = self.load_ocr_files()
        if not files:
            print("\n✗ No OCR text files found.")
            return

        print(f"\nOCR Files Found: {len(files)}")

        # Accumulate raw (prefix, number) pairs across all pages
        all_candidates: list[tuple[str, str]] = []
        for _filename, raw_text in files:
            cleaned = self.clean_text(raw_text)
            candidates = self.extract_tags(cleaned)
            all_candidates.extend(candidates)

        validated = self.validate_tags(all_candidates)
        classified = self.classify_tags(validated)
        self._final_tags = self.remove_duplicates(classified)

        print(f"\nTags Detected: {len(self._final_tags)}")
        self._print_category_counts(self._final_tags)

        self.export_json(self._final_tags)
        self.export_excel(self._final_tags)
        self.generate_summary(self._final_tags)

        print("\nFiles Generated:")
        print("  ✓ instrument_tags.json")
        print("  ✓ instrument_tags.xlsx")
        print("  ✓ tag_summary.json")

        self.print_summary(self._final_tags)

    def load_ocr_files(self) -> list[tuple[str, str]]:
        """
        Load every ``*_text.txt`` from ``ocr_dir``.

        Returns
        -------
        list[tuple[str, str]]
            List of ``(filename, text_content)`` tuples, sorted by filename.
            Files that cannot be read are skipped with a logged warning.
        """
        if not self.ocr_dir.exists():
            msg = f"OCR directory not found: {self.ocr_dir}"
            print(f"\n✗ {msg}")
            self._log.error(msg)
            return []

        txt_files = sorted(self.ocr_dir.glob("*_text.txt"))

        if not txt_files:
            self._log.warning("No *_text.txt files found in %s", self.ocr_dir)
            return []

        print("\nReading OCR Files...")

        results: list[tuple[str, str]] = []
        for path in txt_files:
            try:
                content = path.read_text(encoding="utf-8")
                results.append((path.name, content))
                self._log.debug("Loaded: %s  (%d chars)", path.name, len(content))
            except OSError as exc:
                self._log.warning("Could not read %s: %s", path.name, exc)

        self._files_read = len(results)
        return results

    def clean_text(self, raw_text: str) -> str:
        """
        Normalise OCR text to maximise tag detection accuracy.

        Transformations applied (in order):

        1. Strip leading/trailing whitespace from each line.
        2. Combine adjacent lines where one line is a valid ISA prefix and
           the next non-blank line is a pure digit string, joining them with
           a hyphen (e.g. ``PIT\\n0724`` → ``PIT-0724``).
        3. Replace capital-O characters adjacent to digits with zero (``0``),
           correcting a common Tesseract substitution error.

        Parameters
        ----------
        raw_text:
            Raw content of a ``*_text.txt`` OCR output file.

        Returns
        -------
        str
            Normalised text ready for regex extraction.
        """
        lines = raw_text.splitlines()
        output: list[str] = []
        i = 0

        while i < len(lines):
            stripped = lines[i].strip()

            # Attempt prefix+number combination across adjacent lines
            if re.fullmatch(r"[A-Z]{1,5}", stripped) and stripped in self._prefix_set:
                # Find the next non-empty line
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1

                if j < len(lines) and re.fullmatch(r"[\d]{1,6}", lines[j].strip()):
                    combined = f"{stripped}-{lines[j].strip()}"
                    output.append(combined)
                    i = j + 1
                    continue

            if stripped:
                output.append(stripped)
            i += 1

        joined = "\n".join(output)
        # Fix O/0 OCR substitutions inside digit strings
        joined = _O_TO_ZERO.sub("0", joined)
        return joined

    def extract_tags(self, text: str) -> list[tuple[str, str]]:
        """
        Extract raw ``(prefix, number)`` candidates from normalised text.

        Applies three regex patterns in order of specificity:
        hyphenated → space-separated → fused.  Each match is yielded only
        once per unique ``(prefix, number)`` pair within a single call, but
        duplicates across pages are intentionally preserved so that
        :meth:`remove_duplicates` can produce accurate occurrence counts.

        Parameters
        ----------
        text:
            Normalised OCR text from :meth:`clean_text`.

        Returns
        -------
        list[tuple[str, str]]
            Ordered list of ``(prefix, number)`` pairs including duplicates.
        """
        seen_in_pass: set[tuple[str, str]] = set()
        results: list[tuple[str, str]] = []

        for pattern in _PATTERNS:
            for match in pattern.finditer(text):
                prefix = match.group(1).upper()
                number = match.group(2)
                pair = (prefix, number)
                if pair not in seen_in_pass:
                    seen_in_pass.add(pair)
                    results.append(pair)

        return results

    def validate_tags(
        self, candidates: list[tuple[str, str]]
    ) -> list[tuple[str, str]]:
        """
        Filter candidates to those with a recognised ISA-5.1 prefix.

        Any ``(prefix, number)`` pair whose prefix is not in
        ``self.valid_prefixes`` is discarded as OCR noise.

        Parameters
        ----------
        candidates:
            Raw extraction output from :meth:`extract_tags`.

        Returns
        -------
        list[tuple[str, str]]
            Validated pairs only.
        """
        validated = [
            (prefix, number)
            for prefix, number in candidates
            if prefix in self._prefix_set
        ]
        self._log.debug(
            "Validation: %d candidates → %d valid", len(candidates), len(validated)
        )
        return validated

    def classify_tags(
        self, validated: list[tuple[str, str]]
    ) -> list[dict]:
        """
        Attach a human-readable category to each validated tag.

        The category is determined by the first letter of the prefix using
        ``_CATEGORY_MAP``; unknown first letters map to ``"Unclassified"``.

        Parameters
        ----------
        validated:
            Output of :meth:`validate_tags`.

        Returns
        -------
        list[dict]
            Each dict contains ``tag``, ``prefix``, ``number``, ``category``.
        """
        classified: list[dict] = []
        for prefix, number in validated:
            tag = f"{prefix}-{number}"
            category = _CATEGORY_MAP.get(prefix[0], "Unclassified")
            classified.append(
                {
                    "tag": tag,
                    "prefix": prefix,
                    "number": number,
                    "category": category,
                }
            )
        return classified

    def remove_duplicates(self, classified: list[dict]) -> list[TagRecord]:
        """
        Deduplicate tags and count how many times each appears.

        Tags are compared by their full ``TAG-NUMBER`` string.  The first
        occurrence's metadata (prefix, number, category) is retained; all
        subsequent occurrences only increment the ``occurrences`` counter.

        Parameters
        ----------
        classified:
            Output of :meth:`classify_tags`.

        Returns
        -------
        list[TagRecord]
            Unique tags sorted alphabetically by tag string, each with an
            ``occurrences`` count.
        """
        counter: dict[str, TagRecord] = {}

        for item in classified:
            tag = item["tag"]
            if tag in counter:
                counter[tag]["occurrences"] += 1
            else:
                counter[tag] = TagRecord(
                    tag=tag,
                    prefix=item["prefix"],
                    number=item["number"],
                    category=item["category"],
                    occurrences=1,
                )

        unique = sorted(counter.values(), key=lambda r: r["tag"])
        self._log.info(
            "Deduplication: %d raw → %d unique tags", len(classified), len(unique)
        )
        return unique

    def export_json(self, tags: list[TagRecord]) -> None:
        """
        Write ``instrument_tags.json`` to ``output_dir``.

        Each element in the JSON array contains ``tag``, ``prefix``,
        ``number``, ``category``, and ``occurrences``.

        Parameters
        ----------
        tags:
            Deduplicated tag records from :meth:`remove_duplicates`.
        """
        out_path = self.output_dir / "instrument_tags.json"
        try:
            out_path.write_text(
                json.dumps(tags, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log.info("JSON exported: %s  (%d tags)", out_path.name, len(tags))
        except OSError as exc:
            self._log.error("Failed to write %s: %s", out_path.name, exc)
            raise

    def export_excel(self, tags: list[TagRecord]) -> None:
        """
        Write ``instrument_tags.xlsx`` to ``output_dir``.

        Columns: Tag | Prefix | Number | Category | Occurrences.
        Column widths are auto-sized and the header row is bold.

        Parameters
        ----------
        tags:
            Deduplicated tag records from :meth:`remove_duplicates`.
        """
        out_path = self.output_dir / "instrument_tags.xlsx"

        df = pd.DataFrame(
            [
                {
                    "Tag": r["tag"],
                    "Prefix": r["prefix"],
                    "Number": r["number"],
                    "Category": r["category"],
                    "Occurrences": r["occurrences"],
                }
                for r in tags
            ]
        )

        try:
            with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="Instrument Tags")
                ws = writer.sheets["Instrument Tags"]

                # Bold header row
                from openpyxl.styles import Font, PatternFill, Alignment
                header_font = Font(bold=True, color="FFFFFF")
                header_fill = PatternFill(
                    fill_type="solid", fgColor="2F5496"
                )
                for cell in ws[1]:
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = Alignment(horizontal="center")

                # Auto-size columns
                col_widths = {
                    "A": 16,  # Tag
                    "B": 10,  # Prefix
                    "C": 10,  # Number
                    "D": 16,  # Category
                    "E": 14,  # Occurrences
                }
                for col, width in col_widths.items():
                    ws.column_dimensions[col].width = width

            self._log.info(
                "Excel exported: %s  (%d rows)", out_path.name, len(df)
            )
        except Exception as exc:  # noqa: BLE001
            self._log.error("Failed to write %s: %s", out_path.name, exc)
            raise

    def generate_summary(self, tags: list[TagRecord]) -> None:
        """
        Write ``tag_summary.json`` with aggregate counts by category.

        Parameters
        ----------
        tags:
            Deduplicated tag records from :meth:`remove_duplicates`.
        """
        category_counts: dict[str, int] = {}
        for record in tags:
            cat = record["category"]
            category_counts[cat] = category_counts.get(cat, 0) + 1

        elapsed = round(time.perf_counter() - self._start_time, 2)

        summary = {
            "total_tags": len(tags),
            "ocr_files_processed": self._files_read,
            "execution_time_seconds": elapsed,
            "by_category": category_counts,
            # Flat convenience keys for the common ISA categories
            "pressure_tags":    category_counts.get("Pressure", 0),
            "flow_tags":        category_counts.get("Flow", 0),
            "level_tags":       category_counts.get("Level", 0),
            "temperature_tags": category_counts.get("Temperature", 0),
            "analysis_tags":    category_counts.get("Analysis", 0),
            "position_tags":    category_counts.get("Position", 0),
        }

        out_path = self.output_dir / "tag_summary.json"
        try:
            out_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log.info("Summary written: %s", out_path.name)
        except OSError as exc:
            self._log.error("Failed to write %s: %s", out_path.name, exc)

    def print_summary(self, tags: list[TagRecord]) -> None:
        """Print the final run summary to stdout."""
        elapsed = round(time.perf_counter() - self._start_time, 2)

        print(f"\n{self._SEPARATOR}")
        print("TAG EXTRACTION COMPLETED")
        print(self._SEPARATOR)

        print("\n─── Statistics ───────────────────────────────────")
        print(f"  Total Unique Tags  : {len(tags)}")
        print(f"  OCR Files Read     : {self._files_read}")
        print(f"  Execution Time     : {elapsed}s")
        print(f"  Output Directory   : {self.output_dir}")
        print("──────────────────────────────────────────────────\n")

        self._log.info(
            "Tag extraction complete — %d unique tags  elapsed=%.2fs",
            len(tags),
            elapsed,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _print_category_counts(self, tags: list[TagRecord]) -> None:
        """Print per-category tag counts to stdout."""
        counts: dict[str, int] = {}
        for record in tags:
            cat = record["category"]
            counts[cat] = counts.get(cat, 0) + 1

        for category in [
            "Pressure", "Flow", "Level", "Temperature",
            "Analysis", "Position", "Control",
            "Switch / Speed", "Hand / High", "Valve / Vibration",
            "Unclassified",
        ]:
            n = counts.get(category, 0)
            if n:
                print(f"  {category} Tags: {n}")

    def _print_header(self) -> None:
        print(f"\n{self._SEPARATOR}")
        print("INSTRUMENT TAG EXTRACTION")
        print(self._SEPARATOR)
