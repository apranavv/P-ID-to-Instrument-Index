"""
Configuration constants for the P&ID PDF Image Extraction system.
"""

from pathlib import Path

# ── Base paths ────────────────────────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).resolve().parent.parent

PDF_PATH: Path = BASE_DIR / "data" / "pid.pdf"

OUTPUT_DIR: Path = BASE_DIR / "output"
IMAGE_DIR: Path = OUTPUT_DIR / "images"
PROCESSED_DIR: Path = OUTPUT_DIR / "processed"
LOG_DIR: Path = OUTPUT_DIR / "logs"
LOG_FILE: Path = LOG_DIR / "pdf_processing.log"

# ── Rendering ─────────────────────────────────────────────────────────────────
# fitz.Matrix(RENDER_SCALE, RENDER_SCALE) — 4×4 ≈ 300+ DPI on a 72-dpi base
RENDER_SCALE: float = 4.0

# ── Image output ──────────────────────────────────────────────────────────────
IMAGE_FORMAT: str = "png"
IMAGE_PREFIX: str = "page"

# ── Preprocessing ─────────────────────────────────────────────────────────────
BINARY_THRESHOLD: int = 180          # global threshold value (0-255)
ADAPTIVE_BLOCK_SIZE: int = 31        # must be odd; neighbourhood window size
ADAPTIVE_C: int = 11                 # constant subtracted from weighted mean
MORPH_KERNEL_SIZE: tuple[int, int] = (2, 2)  # morphological cleanup kernel

# ── Tag extraction ────────────────────────────────────────────────────────────
TAG_OUTPUT_DIR: Path = OUTPUT_DIR / "tags"

# ISA-5.1 instrument prefixes (single- and multi-letter).
# Noise tokens such as X, N, HOLD, RRYP are excluded via the _NOISE_TOKENS
# set in tag_reconstructor.py, not here, so legitimate single-letter ISA
# variables (P, T, V …) can be included without producing false positives.
VALID_PREFIXES: list[str] = [
    # Pressure
    "P", "PI", "PT", "PIT", "PIC", "PSV", "PDT", "PCV",
    # Flow
    "F", "FE", "FI", "FT", "FIT", "FIC", "FV", "FCV",
    # Level
    "LI", "LT", "LIC", "LSH", "LSL",
    # Temperature
    "T", "TE", "TI", "TT", "TIC", "TV", "TSH", "TSL",
    # Analysis
    "A", "AI", "AIT",
    # Vibration / Position
    "Z", "ZI", "ZS",
    # Valve / Vessel tags
    "V", "VI",
    # Switches
    "HS", "LS", "FS", "TS",
    # Control / shutdown valves
    "HCV", "SDV",
    # Extended — common in non-ISA / company-specific P&IDs
    "K",                    # Control station / valve
    "MD",                   # Motor drive / mechanical device
    "N",                    # Nozzle / node
    "TN",                   # Terminal node / tank nozzle
    "D",                    # Drain / damper / detector
    "SP",                   # Setpoint / separator
    "E",                    # Heat exchanger / element
    "C",                    # Compressor / controller
    "R",                    # Reactor / regulator
    "G",                    # Generator / gauge
    "J",                    # Junction
    "W",                    # Well / weight
    "X",                    # Unclassified / special
    "Y",                    # Relay / compute
]

# ── Tag reconstruction ─────────────────────────────────────────────────────────
# Maximum vertical pixel gap between a prefix element and its numeric partner.
VERTICAL_DISTANCE_THRESHOLD: int = 60
# Maximum horizontal pixel offset between prefix and number centres.
HORIZONTAL_TOLERANCE: int = 80

# ── Relationship extraction & instrument index ────────────────────────────────
INSTRUMENT_INDEX_DIR: Path = OUTPUT_DIR / "instrument_index"
VISUAL_VALIDATION_DIR: Path = INSTRUMENT_INDEX_DIR / "visual_validation"

SEARCH_RADIUS: int = 500          # pixel radius for spatial neighbour search
HIGH_CONFIDENCE: float = 0.85     # threshold → "high confidence" bucket
MEDIUM_CONFIDENCE: float = 0.65   # threshold → "medium confidence" bucket

# ISA-5.1 prefix → human-readable instrument type
INSTRUMENT_TYPE_MAP: dict[str, str] = {
    # Pressure
    "PIT": "Pressure Indicating Transmitter",
    "PIC": "Pressure Indicating Controller",
    "PT":  "Pressure Transmitter",
    "PI":  "Pressure Indicator",
    "PSV": "Pressure Safety Valve",
    "PCV": "Pressure Control Valve",
    "PDT": "Pressure Differential Transmitter",
    "P":   "Pressure Element",
    # Flow
    "FIT": "Flow Indicating Transmitter",
    "FIC": "Flow Indicating Controller",
    "FT":  "Flow Transmitter",
    "FI":  "Flow Indicator",
    "FCV": "Flow Control Valve",
    "F":   "Flow Element",
    # Level
    "LIC": "Level Indicating Controller",
    "LT":  "Level Transmitter",
    "LI":  "Level Indicator",
    "LSH": "Level Switch High",
    "LSL": "Level Switch Low",
    "L":   "Level Element",
    # Temperature
    "TIC": "Temperature Indicating Controller",
    "TT":  "Temperature Transmitter",
    "TI":  "Temperature Indicator",
    "TSH": "Temperature Switch High",
    "TSL": "Temperature Switch Low",
    "T":   "Temperature Element",
    # Analysis
    "AIT": "Analysis Indicating Transmitter",
    "AI":  "Analysis Indicator",
    "A":   "Analyzer",
    # Position / Vibration
    "ZI":  "Position Indicator",
    "ZS":  "Position Switch",
    "Z":   "Position Element",
    "VI":  "Vibration Indicator",
    "V":   "Valve / Vessel",
    # Switches
    "HS":  "Hand Switch",
    "LS":  "Level Switch",
    "FS":  "Flow Switch",
    "TS":  "Temperature Switch",
    # Control / shutdown
    "HCV": "Hand Control Valve",
    "SDV": "Shutdown Valve",
}

# ── Gemini Vision ─────────────────────────────────────────────────────────────
GEMINI_MODEL: str = "gemini-2.0-flash"
GEMINI_MAX_IMAGE_PX: int = 3000

# ── OpenAI Vision ─────────────────────────────────────────────────────────────
OPENAI_MODEL: str = "gpt-4o"           # full vision model for accurate P&ID reading
OPENAI_MAX_IMAGE_PX: int = 4000       # larger image = finer text detail
OPENAI_MAX_TOKENS: int = 16000        # large enough for complex P&IDs with many instruments

# ── OCR engine selection ──────────────────────────────────────────────────────
# Set OCR_ENGINE to "surya" or "tesseract".
OCR_ENGINE: str = "openai"

# Fall back to Tesseract automatically when Surya fails to initialise.
ENABLE_PADDLE_FALLBACK: bool = True

# Run both Surya and Tesseract on every image and write a comparison report.
# Disable in production — adds significant processing time.
COMPARE_WITH_PADDLE: bool = False

# ── OCR shared settings ───────────────────────────────────────────────────────
OCR_OUTPUT_DIR: Path = OUTPUT_DIR / "ocr"
OCR_LANGUAGE: str = "en"    # Surya language code  ("en", "fr", "de", …)
OCR_USE_GPU: bool = False   # True → use CUDA if available; False → CPU only

# ── Tesseract settings (used when OCR_ENGINE = "tesseract" or as fallback) ───
TESSERACT_CMD: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSERACT_LANGUAGE: str = "eng"   # Tesseract language code
OCR_PSM: int = 11
