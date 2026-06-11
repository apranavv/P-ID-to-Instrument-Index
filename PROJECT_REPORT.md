# AI-Based P&ID Instrument Index Extraction System
### Project Technical Report

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Pipeline Phases — Detailed Description](#4-pipeline-phases)
   - Phase 1: PDF to High-Resolution Image
   - Phase 2: Image Preprocessing
   - Phase 3: AI Vision OCR Extraction
   - Phase 4: Instrument Tag Reconstruction
   - Phase 5: Spatial Relationship Extraction & Index Generation
5. [Module Reference](#5-module-reference)
6. [Configuration System](#6-configuration-system)
7. [Web Interface](#7-web-interface)
8. [Output Artefacts](#8-output-artefacts)
9. [Setup & Installation](#9-setup--installation)
10. [Usage Instructions](#10-usage-instructions)
11. [Design Decisions & Engineering Rationale](#11-design-decisions--engineering-rationale)
12. [Limitations & Future Work](#12-limitations--future-work)

---

## 1. Project Overview

### Problem Statement

Piping and Instrumentation Diagrams (P&IDs) are the definitive engineering drawings used in oil & gas, petrochemical, power generation, and process industries. Every instrument on a plant — pressure transmitters, flow controllers, temperature indicators, shutdown valves — is identified by a unique ISA-5.1 alphanumeric tag (e.g., `PIT-0724`, `TIC-100`, `FV-101`).

Generating an **Instrument Index** — a tabular register of every instrument tag together with its associated pipe line number, connected equipment, and process service — is a mandatory deliverable for engineering projects. Traditionally this is done manually by engineers tracing each instrument on the P&ID by hand, an error-prone process that can take days on a complex drawing.

### Objective

Build a fully automated, AI-powered pipeline that:

1. Accepts a P&ID drawing as input (PDF or raster image).
2. Extracts every instrument tag visible on the drawing.
3. Identifies the spatial context of each tag (connected pipe line, equipment, service fluid).
4. Produces a structured Instrument Index as an Excel workbook, ready for engineering review.

### Scope

The system is designed for **single-page and multi-page P&ID PDFs** using the **ISA-5.1 instrument identification standard**. The OCR engine uses **OpenAI GPT-4o-mini Vision**, which reads engineering notation far more accurately than traditional OCR tools because it understands the semantic context of what it is reading.

---

## 2. System Architecture

### End-to-End Pipeline

```
┌─────────────────────┐
│   Input             │
│  PDF / PNG / JPG    │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Phase 1            │
│  PDF → PNG          │  PyMuPDF at 4× scale (~300 DPI)
│  (extract_pdf.py)   │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Phase 2            │
│  Image              │  Grayscale → Histogram EQ →
│  Preprocessing      │  Global Threshold → Adaptive
│  (preprocess_       │  Threshold → Morphological
│   images.py)        │  Cleanup (OpenCV)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Phase 3            │
│  AI Vision OCR      │  GPT-4o-mini Vision API
│  (run_ocr.py)       │  Returns structured JSON with
│                     │  text + position (% coords)
└────────┬────────────┘
         │  output/ocr/*_ocr.json
         ▼
┌─────────────────────┐
│  Phase 4            │  3-strategy tag reconstruction:
│  Tag Reconstruction │  (1) Inline  (2) Spatial
│  (reconstruct_      │  (3) List-adjacent
│   tags.py)          │  → ISA prefix validation
└────────┬────────────┘
         │  output/tags/reconstructed_tags.json
         ▼
┌─────────────────────┐
│  Phase 5            │  Spatial grid index (O(1) queries)
│  Relationship       │  Classifies: line_number /
│  Extraction         │  equipment / service
│  (build_instrument_ │  → Associates context per tag
│   index.py)         │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Output             │
│  instrument_index   │  Excel + JSON + Visual Overlays
│  .xlsx / .json      │
└─────────────────────┘
```

### Web Interface Layer

A FastAPI server (`server.py`) wraps the entire pipeline. A single-page HTML frontend (`frontend/index.html`) allows users to upload a file through a browser and download the resulting Excel without touching the command line.

```
Browser ──── POST /upload ────► FastAPI (server.py)
             (PDF or image)           │
                                      ├── runs pipeline as subprocess
Browser ◄─── SSE /status/{id} ◄──────┤   (real-time step updates)
             (live progress)          │
Browser ──── GET /download/{id} ─────► instrument_index.xlsx
```

---

## 3. Technology Stack

| Layer | Library / Tool | Version / Notes |
|---|---|---|
| PDF rendering | PyMuPDF (`fitz`) | 4× scale matrix → ~300 DPI |
| Image processing | OpenCV (`cv2`) | Grayscale, threshold, morphology |
| Array maths | NumPy | Kernel operations, overlay drawing |
| AI OCR | OpenAI Python SDK | GPT-4o-mini, `detail="high"` |
| Image I/O | Pillow (PIL) | Base64 encode for Vision API |
| Tag validation | Python `re` | ISA-5.1 prefix regex patterns |
| Data export | pandas + openpyxl | Styled Excel workbooks |
| Web backend | FastAPI + Uvicorn | SSE progress streaming |
| Web frontend | Vanilla HTML/JS/CSS | No framework dependencies |
| Configuration | `.env` file | API key isolation |
| Logging | Python `logging` | UTF-8 file + console handlers |
| Runtime | Python 3.12+ | 3.14 incompatible with ML libs |

---

## 4. Pipeline Phases

### Phase 1 — PDF to High-Resolution Image

**Entry point:** `extract_pdf.py`  
**Module:** `src/pdf_processor.py` → `PDFProcessor`

PyMuPDF opens the input PDF and renders each page using a 4× scale transformation matrix, producing images at approximately 300 DPI. This resolution is the minimum required for reliable text recognition in engineering drawings, which typically contain 6–8 point text inside instrument bubbles.

**Key parameters (config.py):**

| Parameter | Default | Purpose |
|---|---|---|
| `RENDER_SCALE` | `4.0` | DPI multiplier (4× → ~300 DPI from 72 DPI base) |
| `IMAGE_FORMAT` | `"png"` | Lossless PNG — no compression artefacts |
| `IMAGE_PREFIX` | `"page"` | Output filenames: `page_1.png`, `page_2.png` … |

**Output:** `output/images/page_N.png`

---

### Phase 2 — Image Preprocessing

**Entry point:** `preprocess_images.py`  
**Module:** `src/image_preprocessor.py` → `ImagePreprocessor`

Each raw PNG is processed through a four-step pipeline to maximise contrast and remove noise before OCR:

1. **Grayscale conversion** — OpenCV `IMREAD_GRAYSCALE` loads the image as an 8-bit single-channel array.
2. **Histogram equalisation** — `cv2.equalizeHist()` redistributes pixel intensities across the full 0–255 range, darkening faded CAD text and improving tag legibility in scanned or low-contrast drawings.
3. **Global binary threshold** (`page_N_threshold.png`) — A fixed threshold value (default 180) converts the equalised image to pure black-and-white. Good for high-quality prints.
4. **Adaptive Gaussian threshold** (`page_N_adaptive.png`) — A local neighbourhood window (31×31 pixels by default) adapts the threshold to illumination variation across the drawing, handling mixed lighting, scan gradients, and yellowed paper.
5. **Morphological cleanup** (`page_N_processed.png`) — Morphological opening (erosion followed by dilation) removes isolated noise blobs while preserving text stroke connectivity. This is the file forwarded to OCR.

**Key parameters:**

| Parameter | Default | Purpose |
|---|---|---|
| `BINARY_THRESHOLD` | `180` | Global threshold value |
| `ADAPTIVE_BLOCK_SIZE` | `31` | Neighbourhood window (must be odd) |
| `ADAPTIVE_C` | `11` | Constant subtracted from local mean |
| `MORPH_KERNEL_SIZE` | `(2, 2)` | Erosion/dilation kernel |

**Output:** `output/processed/page_N_processed.png` (OCR input), plus `_threshold.png` and `_adaptive.png` for visual comparison.

---

### Phase 3 — AI Vision OCR Extraction

**Entry point:** `run_ocr.py`  
**Module:** `src/openai_ocr_processor.py` → `OpenAIOCRProcessor`

#### Why Vision LLM instead of Tesseract?

Traditional OCR engines (Tesseract, PaddleOCR) fail on P&ID drawings for two reasons:

1. **Instrument bubbles** — tags like `PIT-0724` are printed in two lines inside a circle (`PIT` above, `0724` below). Tesseract reads these as two separate, unrelated words and never reconstructs the complete tag.
2. **CAD font artifacts** — engineering drawings use custom CAD fonts, gridlines, and dense graphical elements that confuse character segmentation.

GPT-4o-mini Vision reads the drawing as a human would — it understands the visual context and returns complete tags as single elements.

#### OCR Prompt Design

The prompt instructs the model to act as a pure OCR system, returning only text actually visible in the image. Critically, **no example instrument tags are included in the prompt** — early testing showed that including examples caused the model to hallucinate tags it had seen as examples, even when they were not present in the drawing.

```
"ONLY return text you can literally see in the image.
Do NOT invent, guess, or use examples."
```

#### API Call

- Image is resized to max 2000px (longest side) before base64 encoding
- Sent with `detail="high"` so the API tiles the image for fine-grained reading
- `response_format={"type": "json_object"}` forces valid JSON output
- Response contains percentage-based coordinates (`x_pct`, `y_pct`, `w_pct`, `h_pct`)

#### Coordinate Conversion

Percentage coordinates from the API are converted to absolute pixel coordinates based on the original (pre-resize) image dimensions, so all downstream spatial operations work in a consistent pixel space:

```
center_x = x_pct / 100 × image_width
center_y = y_pct / 100 × image_height
```

#### Engine Switching

`run_ocr.py` reads `OCR_ENGINE` from `config.py` and dispatches to the appropriate processor class. All processors implement the same output schema so downstream modules require no modification when switching engines.

| Engine value | Processor | Status |
|---|---|---|
| `"openai"` | `OpenAIOCRProcessor` | Active (default) |
| `"gemini"` | `GeminiOCRProcessor` | Available (requires quota) |
| `"surya"` | `SuryaOCRProcessor` | Available (Python 3.12 venv) |
| `"tesseract"` | `OCRProcessor` | Available (fallback) |

**Output schema per element:**
```json
{
  "text":       "TIC-100",
  "confidence": 1.0,
  "bbox":       [[x1,y1],[x2,y1],[x2,y2],[x1,y2]],
  "center_x":   425.0,
  "center_y":   310.0,
  "page":       1
}
```

**Output files:** `output/ocr/page_N_ocr.json`, `page_N_text.txt`, `ocr_summary.json`

---

### Phase 4 — Instrument Tag Reconstruction

**Entry point:** `reconstruct_tags.py`  
**Module:** `src/tag_reconstructor.py` → `TagReconstructor`

Even with Vision LLM OCR, instrument tags sometimes appear as separate prefix and number elements because they are physically separated in the drawing (prefix inside the bubble top half, number in the bottom half). This phase reassembles them using three complementary strategies.

#### Strategy 1 — Inline Detection (highest priority)

Applied to every OCR element's text. Regular expressions scan for complete `PREFIX-NUMBER` patterns within a single element:

| Pattern | Matches |
|---|---|
| `[A-Z]{1,5}[-–—]+\d{1,6}` | `PIT-0724`, `TIC—100` |
| `[A-Z]{1,5}\s{1,3}\d{2,6}` | `PIT 0724`, `TIC 100` |
| `[A-Z]{1,5}\d{2,6}` | `PIT0724` (fused) |

Elements containing `/` or `,` are split first, allowing combined entries like `P-2416/P-2417` to yield two separate tags.

#### Strategy 2 — Spatial Pairing

For prefix elements not captured inline, the algorithm searches for a numeric element positioned **directly below** within configurable pixel thresholds:

- `VERTICAL_DISTANCE_THRESHOLD = 60px` — the number must be below the prefix, within 60 pixels
- `HORIZONTAL_TOLERANCE = 80px` — centres must align horizontally within 80 pixels

The closest valid numeric partner within these constraints is selected, preventing cross-pairing between adjacent instrument columns on dense drawings.

#### Strategy 3 — List-Adjacent Fallback

When no spatial partner is found, the element immediately following the prefix in OCR scan order is checked. If it is a pure numeric string (2–6 digits), the pair is accepted. This handles drawings where instrument tags are listed in a table without spatial alignment cues.

#### Validation & Deduplication

After reconstruction, all candidates pass through two filters:

1. **ISA prefix allow-list** — the `VALID_PREFIXES` list in `config.py` contains all accepted ISA-5.1 measurement variable letters. Tags with prefixes not on this list are discarded.
2. **Noise token exclusion** — the `_NOISE_TOKENS` set prevents pipe specification fragments (e.g., `NPS`, `RT`, `L` from pipe designations like `2"-NPS-3-1/2"-RT/L-53`) from being misidentified as instrument prefixes.

Duplicate tags (same tag string found by multiple strategies or on multiple pages) are collapsed to a single record, retaining the highest-confidence instance and recording the occurrence count.

**Number padding:** Numbers shorter than 4 digits are zero-padded (`100` → `0100`) to produce canonical ISA tag format.

**Output files:**
- `output/tags/reconstructed_tags.json` — machine-readable tag list
- `output/tags/reconstructed_tags.xlsx` — styled Excel (Tag / Prefix / Number / Confidence / Occurrences)
- `output/tags/reconstruction_report.json` — aggregate statistics
- `output/tags/reconstruction_debug.txt` — human-readable match/reject log

---

### Phase 5 — Spatial Relationship Extraction & Index Generation

**Entry point:** `build_instrument_index.py`  
**Module:** `src/relationship_extractor.py` → `RelationshipExtractor`

This phase answers the question: *what is this instrument connected to?*

#### Element Classification

Every OCR element is classified into one of four categories using regex and keyword matching:

| Type | Detection method | Example |
|---|---|---|
| `line_number` | Regex: `\d{1,4}["°]-[A-Z]{2,6}-\d{3,6}` | `20"-LFG-9853` |
| `equipment` | Regex: `^[A-Z]{1,2}-\d{3,5}$` | `V-0701`, `E-1204` |
| `service` | 1–4 all-alpha words + keyword match | `LEAN FUEL GAS` |
| `other` | Anything else | Titles, notes, values |

#### Spatial Index (`_SpatialGrid`)

A grid-based spatial index partitions the image coordinate space into 200×200 pixel cells. Each element is stored in the cell containing its centre. Radius queries check only the cells that could contain points within the query radius — approximately `(2·⌈r/cell⌉+1)²` cells — yielding O(1)-amortised performance regardless of drawing density.

#### Relationship Association

For each reconstructed instrument tag:

1. The corresponding OCR element is located in the element list (exact match, then substring match for combined entries).
2. All elements within `SEARCH_RADIUS = 500px` of the tag centre are retrieved from the spatial index.
3. Candidates are partitioned by type (`line_number`, `equipment`, `service`).
4. The **closest** candidate of each type is selected as the associated object.
5. A combined confidence score is computed as the mean of the tag confidence and the associated element confidences.

#### Confidence Scoring

| Tier | Threshold | Interpretation |
|---|---|---|
| High | ≥ 0.85 | Tag and all relationships reliably extracted |
| Medium | 0.65 – 0.85 | Tag found; some relationships uncertain |
| Low | < 0.65 | Manual review recommended |

#### Output Files

| File | Content |
|---|---|
| `instrument_index.xlsx` | Main deliverable — Tag / Instrument Type / Line Number / Equipment / Service / Confidence |
| `instrument_index.json` | Machine-readable version of the index |
| `relationship_debug.txt` | Per-tag listing of all nearby objects considered and final selections |
| `confidence_report.json` | Count of tags per confidence tier |
| `visual_validation/*.png` | OpenCV overlay images at 25% scale showing tag–relationship links |

---

## 5. Module Reference

| File | Class | Responsibility |
|---|---|---|
| `src/config.py` | — | All constants, paths, engine settings, prefix lists |
| `src/pdf_processor.py` | `PDFProcessor` | PDF → PNG (Phase 1) |
| `src/image_preprocessor.py` | `ImagePreprocessor` | OpenCV preprocessing pipeline (Phase 2) |
| `src/openai_ocr_processor.py` | `OpenAIOCRProcessor` | GPT-4o-mini Vision OCR (Phase 3, active) |
| `src/gemini_ocr_processor.py` | `GeminiOCRProcessor` | Gemini Vision OCR (Phase 3, alternate) |
| `src/surya_ocr_processor.py` | `SuryaOCRProcessor` | Surya OCR (Phase 3, alternate, Python 3.12) |
| `src/ocr_processor.py` | `OCRProcessor` | Tesseract OCR (Phase 3, fallback) |
| `src/tag_reconstructor.py` | `TagReconstructor` | 3-strategy tag reconstruction + validation (Phase 4) |
| `src/relationship_extractor.py` | `RelationshipExtractor` | Spatial indexing + instrument index (Phase 5) |
| `src/tag_extractor.py` | `TagExtractor` | Legacy direct-extraction helper |
| `run_ocr.py` | — | Engine dispatcher entry point |
| `extract_pdf.py` | — | Phase 1 entry point |
| `preprocess_images.py` | — | Phase 2 entry point |
| `reconstruct_tags.py` | — | Phase 4 entry point |
| `build_instrument_index.py` | — | Phase 5 entry point |
| `server.py` | FastAPI `app` | Web API — upload / status SSE / download |
| `frontend/index.html` | — | Single-page browser UI |

---

## 6. Configuration System

All tuneable parameters are centralised in `src/config.py`. No hardcoded values exist in processing modules.

### ISA-5.1 Prefix Allow-List (`VALID_PREFIXES`)

Controls which letter combinations are accepted as instrument tag prefixes. The list covers standard ISA-5.1 measurement variables:

| Category | Prefixes |
|---|---|
| Pressure | P, PI, PT, PIT, PIC, PSV, PDT, PCV |
| Flow | F, FE, FI, FT, FIT, FIC, FV, FCV |
| Level | LI, LT, LIC, LSH, LSL |
| Temperature | T, TE, TI, TT, TIC, TV, TSH, TSL |
| Analysis | A, AI, AIT |
| Vibration/Position | Z, ZI, ZS, V, VI |
| Switches | HS, LS, FS, TS |
| Control/Shutdown | HCV, SDV |
| Extended | K, MD, N, TN, D, SP, E, C, R, G, J, W, X, Y |

Adding a prefix to this list is sufficient to start recognising that instrument type — no code changes are required.

### Spatial Thresholds

| Parameter | Default | Effect |
|---|---|---|
| `VERTICAL_DISTANCE_THRESHOLD` | 60 px | Max vertical gap for spatial tag pairing |
| `HORIZONTAL_TOLERANCE` | 80 px | Max horizontal misalignment for pairing |
| `SEARCH_RADIUS` | 500 px | Radius for relationship search around each tag |

### OpenAI Settings

| Parameter | Default | Notes |
|---|---|---|
| `OPENAI_MODEL` | `gpt-4o-mini` | Cost-optimised vision model |
| `OPENAI_MAX_IMAGE_PX` | 2000 | Max dimension before base64 encoding |
| `OPENAI_MAX_TOKENS` | 4096 | Response token limit |

---

## 7. Web Interface

### Backend (`server.py`)

A FastAPI application providing three REST endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the single-page frontend HTML |
| `/upload` | POST | Accepts file upload; clears previous output; starts pipeline as async background task; returns `job_id` |
| `/status/{job_id}` | GET | Server-Sent Events (SSE) stream of pipeline step states |
| `/download/{job_id}` | GET | Returns `instrument_index.xlsx` as a file download |

#### Pipeline Step States

Each of the six pipeline steps cycles through: `pending → running → done / error / skip`.

Steps 2 (PDF extraction) and 3 (preprocessing) are set to `skip` when the upload is a raster image rather than a PDF, since preprocessed images are placed directly into `output/processed/`.

### Frontend (`frontend/index.html`)

A self-contained single HTML file with embedded CSS and JavaScript. No external dependencies, CDN resources, or build step required.

**Features:**
- Drag-and-drop file upload zone (PDF, PNG, JPG, TIF accepted)
- Click-to-browse file selection
- Real-time pipeline progress display using SSE (`EventSource`)
- Per-step status icons (pending / running / done / error / skipped)
- Download button appears automatically on completion
- "Process another file" restart without page reload

---

## 8. Output Artefacts

### Primary Deliverable

**`output/instrument_index/instrument_index.xlsx`**

| Column | Description |
|---|---|
| Tag | ISA instrument tag (e.g., `TIC-100`) |
| Instrument Type | Human-readable function (e.g., `Temperature Indicating Controller`) |
| Line Number | Nearest pipe line designation (e.g., `4"-SG-1001`) |
| Equipment | Connected equipment tag (e.g., `E-1204`) |
| Service | Process fluid/service (e.g., `STEAM`) |
| Confidence | Aggregate confidence score (0.0 – 1.0) |

### Supporting Files

| File | Location | Purpose |
|---|---|---|
| `instrument_index.json` | `output/instrument_index/` | Machine-readable index |
| `reconstructed_tags.json` | `output/tags/` | Tag list with prefix/number split |
| `reconstructed_tags.xlsx` | `output/tags/` | Tag-only Excel for review |
| `reconstruction_report.json` | `output/tags/` | Pipeline statistics |
| `reconstruction_debug.txt` | `output/tags/` | Match/reject audit log |
| `relationship_debug.txt` | `output/instrument_index/` | Per-tag spatial search results |
| `confidence_report.json` | `output/instrument_index/` | Confidence tier breakdown |
| `page_N_relationships.png` | `output/instrument_index/visual_validation/` | OpenCV overlay at 25% scale |
| `page_N_ocr.json` | `output/ocr/` | Raw OCR results per page |
| `ocr_summary.json` | `output/ocr/` | OCR run statistics |
| `pdf_processing.log` | `output/logs/` | Full debug log |

---

## 9. Setup & Installation

### Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.12 or later (not 3.14 — ML libraries incompatible) |
| Tesseract OCR (optional) | 5.x, installed to default Windows path |
| OpenAI API key | From https://platform.openai.com/api-keys |

### Installation

```powershell
# 1. Clone / download the project
cd C:\Users\<username>\pid-ai-extractor

# 2. Create a virtual environment with Python 3.12
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install all dependencies
pip install pymupdf opencv-python numpy pillow pandas openpyxl \
            openai fastapi uvicorn python-multipart python-dotenv

# 4. Create the API key file
# Create .env in the project root:
#   OPENAI_API_KEY=sk-proj-...
```

### Directory Structure

```
pid-ai-extractor/
├── data/                        ← place input PDF here as pid.pdf
├── output/
│   ├── images/                  ← Phase 1 output
│   ├── processed/               ← Phase 2 output (OCR input)
│   ├── ocr/                     ← Phase 3 output
│   ├── tags/                    ← Phase 4 output
│   ├── instrument_index/        ← Phase 5 output (final Excel)
│   └── logs/
├── src/
│   ├── config.py
│   ├── pdf_processor.py
│   ├── image_preprocessor.py
│   ├── openai_ocr_processor.py
│   ├── gemini_ocr_processor.py
│   ├── surya_ocr_processor.py
│   ├── ocr_processor.py
│   ├── tag_reconstructor.py
│   └── relationship_extractor.py
├── frontend/
│   └── index.html
├── extract_pdf.py
├── preprocess_images.py
├── run_ocr.py
├── reconstruct_tags.py
├── build_instrument_index.py
├── server.py
└── .env
```

---

## 10. Usage Instructions

### Option A — Web Interface (Recommended)

```powershell
# Start the server
$env:PYTHONUTF8 = "1"
python server.py
```

1. Open **http://localhost:8000** in any browser.
2. Drag your P&ID file (PDF or image) onto the upload zone.
3. Click **Extract Instrument Index**.
4. Watch the pipeline progress in real time.
5. Click **Download instrument_index.xlsx** when complete.

### Option B — Command Line (Step by Step)

```powershell
# Set encoding for Windows terminal
$env:PYTHONUTF8 = "1"

# Place input file
# PDF: copy to data\pid.pdf
# Image: copy to output\processed\page_1_processed.png

# Run each phase in order:
python extract_pdf.py          # Phase 1 (PDF only)
python preprocess_images.py    # Phase 2 (PDF only)
python run_ocr.py              # Phase 3 (always)
python reconstruct_tags.py     # Phase 4 (always)
python build_instrument_index.py  # Phase 5 (always)
```

### Adapting to a New P&ID

1. Run the pipeline and examine `output/tags/reconstruction_debug.txt`.
2. Look at the **REJECTED** section — if valid instrument tags appear there with reason `Invalid prefix`, add their prefixes to `VALID_PREFIXES` in `src/config.py`.
3. Re-run `reconstruct_tags.py` and `build_instrument_index.py`.

---

## 11. Design Decisions & Engineering Rationale

### Vision LLM over Traditional OCR

Tesseract's page segmentation model is designed for prose text. P&ID instrument bubbles violate every assumption it makes: text is circular, split across two lines, surrounded by graphical elements, and uses CAD fonts. GPT-4o-mini Vision reads the drawing holistically and returns complete tags as units.

### Percentage Coordinates from the API

The Vision API cannot return absolute pixel coordinates because it operates on a resized copy of the image. Returning percentage coordinates (relative to image dimensions) is the natural solution — they are converted to pixel space after the call using the known original dimensions, preserving full precision throughout the pipeline.

### Three-Strategy Tag Reconstruction

No single strategy is sufficient across all P&ID styles:
- **Inline** handles Vision LLM results where the tag is already assembled.
- **Spatial** handles split-element results where prefix and number are separate bubbles.
- **Adjacent** handles list-format drawings where tags appear in columns without geometric proximity.

### Grid Spatial Index

A naïve O(n²) all-pairs distance computation would process every element against every other element per tag. With 200–500 OCR elements per page this is acceptable, but the grid index reduces the search to a small constant number of cells for any reasonable `SEARCH_RADIUS`, making the system robust for large, dense drawings.

### Centralised Configuration

All threshold values, model names, paths, and prefix lists live in one file (`config.py`). This allows domain engineers to tune the system for a specific P&ID standard without touching any processing code.

### Server-Sent Events for Progress

SSE is the simplest push mechanism available in the browser without WebSocket complexity. The backend writes job state to an in-memory dict; the SSE endpoint polls that dict at 600ms intervals and streams updates. The connection closes automatically when the job reaches `complete` or `error`.

---

## 12. Limitations & Future Work

### Current Limitations

| Limitation | Impact |
|---|---|
| OpenAI API cost (~$0.01–0.05/image) | Not free; requires account credits |
| Single concurrent job | Server processes one drawing at a time |
| Fixed output paths | Running a second job overwrites first job's files |
| Service name detection | Requires keywords from a fixed vocabulary; unusual service names may be missed |
| Rotated text | The API handles some rotation, but extreme angles reduce accuracy |
| Scanned drawings < 200 DPI | Text too blurry for reliable extraction even after preprocessing |

### Potential Enhancements

1. **Multi-page parallelism** — Process pages concurrently with `asyncio.gather()` to reduce wall-clock time on large PDFs.
2. **GPT-4o upgrade** — Switching `OPENAI_MODEL` to `gpt-4o` improves accuracy on very dense or low-quality drawings at higher cost.
3. **Image quadrant splitting** — For drawings with many small tags, splitting the processed image into four overlapping quadrants before OCR increases effective resolution.
4. **Job isolation** — Per-job output directories (keyed by `job_id`) would allow concurrent processing and preserve results across multiple uploads.
5. **ISA standard extension** — Adding `INSTRUMENT_TYPE_MAP` entries for company-specific prefixes and adding them to `VALID_PREFIXES` adapts the system to proprietary tag conventions without code changes.
6. **Database backend** — Replacing the in-memory `_jobs` dict with SQLite or Redis enables persistence across server restarts and multi-worker deployments.

---

*Document generated for project submission — P&ID AI Instrument Index Extractor.*  
*System developed and tested on Windows 11, Python 3.12, OpenAI GPT-4o-mini Vision.*
