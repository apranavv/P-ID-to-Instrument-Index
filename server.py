"""
FastAPI backend for the P&ID Instrument Index Extractor web UI.

Run:
    python server.py
Then open http://localhost:8000 in your browser.
"""

import asyncio
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
OUTPUT_DIR = BASE_DIR / "output"
DATA_DIR = BASE_DIR / "data"
EXCEL_OUTPUT = OUTPUT_DIR / "instrument_index" / "instrument_index.xlsx"

app = FastAPI(title="P&ID Extractor")

# Serve static files (frontend)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# In-memory job store  {job_id: {...}}
_jobs: dict[str, dict] = {}

STEP_LABELS = [
    "File received",
    "Extracting PDF pages",
    "Preprocessing images",
    "OCR extraction (Vision AI)",
    "Reconstructing instrument tags",
    "Building instrument index",
]


def _new_job() -> dict:
    return {
        "status": "pending",   # pending | running | complete | error
        "steps": ["pending"] * len(STEP_LABELS),
        "logs": [],
        "error": "",
    }


async def _run(cmd: list[str]) -> tuple[bool, str]:
    env = {**os.environ, "PYTHONUTF8": "1"}
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=str(BASE_DIR),
        env=env,
    )
    raw, _ = await proc.communicate()
    text = raw.decode("utf-8", errors="replace")
    return proc.returncode == 0, text


async def _pipeline(job_id: str, is_pdf: bool) -> None:
    job = _jobs[job_id]
    job["status"] = "running"
    py = sys.executable

    def mark(step: int, state: str, log: str = "") -> None:
        job["steps"][step] = state
        if log:
            job["logs"].append(log.strip())

    # ── Step 0: file received (already done) ─────────────────────────────────
    mark(0, "done")

    # ── Step 1: extract PDF pages ─────────────────────────────────────────────
    if is_pdf:
        mark(1, "running")
        ok, out = await _run([py, "extract_pdf.py"])
        if not ok:
            mark(1, "error", out[-500:])
            job["status"] = "error"
            job["error"] = "PDF extraction failed. Check logs."
            return
        mark(1, "done")
    else:
        mark(1, "skip")

    # ── Step 2: preprocess ────────────────────────────────────────────────────
    if is_pdf:
        mark(2, "running")
        ok, out = await _run([py, "preprocess_images.py"])
        if not ok:
            mark(2, "error", out[-500:])
            job["status"] = "error"
            job["error"] = "Preprocessing failed. Check logs."
            return
        mark(2, "done")
    else:
        mark(2, "skip")

    # ── Step 3: OCR ───────────────────────────────────────────────────────────
    mark(3, "running")
    ok, out = await _run([py, "run_ocr.py"])
    if not ok:
        mark(3, "error", out[-500:])
        job["status"] = "error"
        job["error"] = "OCR failed. Check logs."
        return
    mark(3, "done", out[-200:])

    # ── Step 4: reconstruct tags ──────────────────────────────────────────────
    mark(4, "running")
    ok, out = await _run([py, "reconstruct_tags.py"])
    if not ok:
        mark(4, "error", out[-500:])
        job["status"] = "error"
        job["error"] = "Tag reconstruction failed. Check logs."
        return
    mark(4, "done", out[-200:])

    # ── Step 5: build index ───────────────────────────────────────────────────
    mark(5, "running")
    ok, out = await _run([py, "build_instrument_index.py"])
    if not ok:
        mark(5, "error", out[-500:])
        job["status"] = "error"
        job["error"] = "Index build failed. Check logs."
        return
    mark(5, "done", out[-200:])

    job["status"] = "complete"


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.post("/upload")
async def upload(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        raise HTTPException(400, "Unsupported file type. Upload a PDF or image.")

    is_pdf = suffix == ".pdf"

    # Clear old output so stale files don't pollute results
    for d in ["images", "processed", "ocr", "tags", "instrument_index"]:
        target = OUTPUT_DIR / d
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if is_pdf:
        dest = DATA_DIR / "pid.pdf"
    else:
        # Drop image straight into processed/ so OCR can read it immediately
        (OUTPUT_DIR / "processed").mkdir(parents=True, exist_ok=True)
        dest = OUTPUT_DIR / "processed" / "page_1_processed.png"

    with open(dest, "wb") as fh:
        shutil.copyfileobj(file.file, fh)

    job_id = str(uuid.uuid4())
    _jobs[job_id] = _new_job()

    background_tasks.add_task(_pipeline, job_id, is_pdf)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
async def status_stream(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")

    async def _event_stream():
        while True:
            job = _jobs[job_id]
            payload = json.dumps({
                "status": job["status"],
                "steps": job["steps"],
                "error": job["error"],
                "logs": job["logs"][-5:],   # last 5 log lines
            })
            yield f"data: {payload}\n\n"
            if job["status"] in ("complete", "error"):
                break
            await asyncio.sleep(0.6)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/download/{job_id}")
async def download(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    if _jobs[job_id]["status"] != "complete":
        raise HTTPException(400, "Job not complete yet")
    if not EXCEL_OUTPUT.exists():
        raise HTTPException(404, "Output file not found")
    return FileResponse(
        str(EXCEL_OUTPUT),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="instrument_index.xlsx",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
