# P&ID AI Extractor — Phase 1: PDF to Image

Converts engineering P&ID PDF drawings into high-resolution PNG images (300+ DPI) for downstream OCR and AI-based instrument tag detection.

## Project Structure

```
pid-ai-extractor/
├── data/
│   └── pid.pdf              ← place your P&ID PDF here
├── output/
│   ├── images/              ← rendered page PNGs written here
│   └── logs/
│       └── pdf_processing.log
├── src/
│   ├── __init__.py
│   ├── config.py            ← all path and rendering constants
│   └── pdf_processor.py     ← PDFProcessor class
├── extract_pdf.py           ← entry point
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11+
- PyMuPDF (`fitz`) ≥ 1.23.0

## Installation

### 1. Clone / download the project

```bash
git clone <repo-url>
cd pid-ai-extractor
```

### 2. Create and activate a virtual environment

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

1. Place your P&ID PDF at `data/pid.pdf`.
2. Run the extractor:

```bash
python extract_pdf.py
```

### Expected console output

```
=================================================
P&ID PDF IMAGE EXTRACTION
=================================================

Loading PDF...
✓ PDF Loaded

Total Pages: 3

Processing Page 1...
✓ Saved: output/images/page_1.png

Processing Page 2...
✓ Saved: output/images/page_2.png

Processing Page 3...
✓ Saved: output/images/page_3.png

=================================================
PROCESS COMPLETED
=================================================

Total Images Generated: 3

─── Statistics ───────────────────────────────────
  PDF Name      : pid.pdf
  Page Count    : 3
  Images Saved  : 3
  Execution Time: 4.31s
  Output Folder : output/images
──────────────────────────────────────────────────
```

## Output Structure

```
output/
├── images/
│   ├── page_1.png
│   ├── page_2.png
│   └── page_3.png
└── logs/
    └── pdf_processing.log
```

## Configuration

Edit [src/config.py](src/config.py) to change:

| Constant | Default | Description |
|---|---|---|
| `PDF_PATH` | `data/pid.pdf` | Input PDF location |
| `OUTPUT_DIR` | `output/` | Root output directory |
| `IMAGE_DIR` | `output/images/` | PNG output folder |
| `LOG_DIR` | `output/logs/` | Log file folder |
| `RENDER_SCALE` | `4.0` | Rendering scale (4×4 ≈ 300 DPI) |

## Error Handling

The system exits with a clear message and logs the failure for:

- PDF file not found
- Corrupted / unreadable PDF
- No pages in PDF
- OS permission errors on the input file

## Next Phases

- **Phase 2** — OCR text extraction (pytesseract / Azure OCR)
- **Phase 3** — AI instrument tag detection and classification
- **Phase 4** — Structured instrument index export (Excel / JSON)
