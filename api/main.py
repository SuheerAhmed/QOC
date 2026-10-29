"""FastAPI: upload audio → STT → LLM correct → English bullet analysis.

  uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import json
import os
import re
import threading
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

UPLOAD_DIR = ROOT / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR = ROOT / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".amr", ".wma", ".webm"}

STT_OPTIONS = [
    {
        "id": "whisper",
        "label": "Whisper large-v3",
        "detail": "Stereo L=Agent / R=Customer (default)",
    },
    {
        "id": "moss",
        "label": "MOSS diarize",
        "detail": "Full-mix diarization (needs local MOSS weights)",
    },
    {
        "id": "wav2vec2",
        "label": "Wav2Vec2 Urdu",
        "detail": "Urdu CTC model",
    },
    {
        "id": "gemma",
        "label": "Gemma 4 E2B-IT",
        "detail": "Local multimodal ASR (needs local weights)",
    },
]

LLM_OPTIONS = [
    {
        "id": "qwen/qwen3-30b-a3b-instruct-2507",
        "label": "Qwen3 30B (OpenRouter)",
        "backend": "openrouter",
    },
    {
        "id": "qwen/qwen-2.5-72b-instruct",
        "label": "Qwen2.5 72B (OpenRouter)",
        "backend": "openrouter",
    },
    {
        "id": "qwen3:30b-a3b-instruct-2507-q4_K_M",
        "label": "Qwen3 30B local (Ollama)",
        "backend": "ollama",
    },
]

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_asr_cache: dict[str, Any] = {}
_asr_lock = threading.Lock()

app = FastAPI(title="QOC Call Analysis", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_")
    return (stem or "call")[:80]


def _run_path(job_id: str) -> Path:
    return RUNS_DIR / f"{job_id}.json"


def _persist_job(job: dict[str, Any]) -> None:
    path = _run_path(str(job["id"]))
    path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_job(job_id: str) -> dict[str, Any] | None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job:
            return dict(job)
    path = _run_path(job_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    data.setdefault("id", job_id)
    with _jobs_lock:
        _jobs[job_id] = data
    return dict(data)


def _list_runs() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in RUNS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("status") != "done":
            continue
        result = data.get("result") or {}
        source_name = (
            data.get("source_name")
            or result.get("source_name")
            or result.get("file")
            or data.get("file")
            or path.stem
        )
        items.append(
            {
                "id": data.get("id") or path.stem,
                "source_name": source_name,
                "file": result.get("file") or data.get("file"),
                "stt_engine": result.get("stt_engine") or data.get("stt_engine"),
                "llm_model": result.get("llm_model") or data.get("llm_model"),
                "turn_count": result.get("turn_count"),
                "created_at": data.get("created_at"),
                "updated_at": data.get("updated_at"),
                "bullet_count": len(result.get("bullets") or []),
            }
        )
    items.sort(key=lambda r: r.get("updated_at") or r.get("created_at") or "", reverse=True)
    return items


def _set_job(job_id: str, **fields: Any) -> None:
    with _jobs_lock:
        job = _jobs.setdefault(job_id, {"id": job_id})
        job.update(fields)
        job["updated_at"] = datetime.now(timezone.utc).isoformat()
        snapshot = dict(job)
    try:
        _persist_job(snapshot)
    except OSError:
        pass


def _get_asr(engine: str, model: str | None = None):
    key = f"{engine}:{model or 'default'}"
    with _asr_lock:
        if key in _asr_cache:
            return _asr_cache[key]

    import transcribe as tr

    tr.configure_output_dirs(engine, whisper_model=model or tr.WHISPER_MODEL)

    if engine == "moss":
        from moss_asr import MossTranscriber

        asr = MossTranscriber(model_id=model or None)
    elif engine == "gemma":
        from gemma_asr import GemmaTranscriber, resolve_gemma_model_id

        asr = GemmaTranscriber(model_id=model or resolve_gemma_model_id())
    elif engine == "wav2vec2":
        asr = tr.Wav2Vec2Transcriber(use_lm=True, beam_width=100)
    else:
        asr = tr.WhisperTranscriber(model or tr.WHISPER_MODEL, tr.BATCH_SIZE_DEFAULT, tr.BEAMS_DEFAULT)
        asr.model_id = model or tr.WHISPER_MODEL

    with _asr_lock:
        _asr_cache[key] = asr
    return asr


def _run_pipeline(job_id: str, audio_path: Path, stt_engine: str, llm_model: str) -> None:
    try:
        _set_job(job_id, status="running", stage="stt", progress=0.1, message="Transcribing…")

        import transcribe as tr
        from api.analysis import summarize_dialogue_bullets
        from llm_correct import TranscriptCorrector, format_turns, write_corrected

        # Align LLM backend with selected model id
        if llm_model.startswith("qwen/") or "/" in llm_model:
            os.environ["LLM_BACKEND"] = "openrouter"
        elif ":" in llm_model:
            os.environ["LLM_BACKEND"] = "ollama"
        os.environ["LLM_MODEL"] = llm_model

        tr.configure_output_dirs(stt_engine, whisper_model=tr.WHISPER_MODEL)
        asr = _get_asr(stt_engine)

        keywords: list[str] = []
        if tr.KEYWORDS_FILE.exists():
            keywords = [
                k.strip()
                for k in tr.KEYWORDS_FILE.read_text(encoding="utf-8").splitlines()
                if k.strip() and not k.startswith("#")
            ]

        if stt_engine == "moss":
            result = tr.process_file_moss(audio_path, asr, keywords)
        else:
            result = tr.process_file(
                audio_path,
                asr,
                tr.TOP_DB_DEFAULT,
                keywords,
                from_cleaned=False,
            )

        turns = result.get("turns") or []
        _set_job(
            job_id,
            stage="llm",
            progress=0.55,
            message="Correcting dialogue…",
            stt_turns=len(turns),
        )

        corrector = TranscriptCorrector(model=llm_model)
        corrected = corrector.correct_result(result)
        fixed = corrected.get("corrected_turns") or turns
        write_corrected(
            tr.LLM_TXT_DIR / audio_path.stem,
            corrected,
            source_stem=audio_path.stem,
        )

        _set_job(job_id, stage="analysis", progress=0.8, message="Writing English summary…")
        bullets = summarize_dialogue_bullets(fixed, corrector=corrector)

        with _jobs_lock:
            source_name = (_jobs.get(job_id) or {}).get("source_name") or audio_path.name
        _set_job(
            job_id,
            status="done",
            stage="done",
            progress=1.0,
            message="Complete",
            result={
                "file": audio_path.name,
                "source_name": source_name,
                "stt_engine": stt_engine,
                "llm_model": llm_model,
                "bullets": bullets,
                "dialogue": format_turns(fixed),
                "turn_count": len(fixed),
            },
        )
    except Exception as exc:
        _set_job(
            job_id,
            status="error",
            stage="error",
            progress=1.0,
            message=str(exc),
            error=traceback.format_exc()[-2000:],
        )


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/options")
def options():
    default_llm = os.getenv("LLM_MODEL", LLM_OPTIONS[0]["id"])
    default_stt = "whisper"
    return {
        "stt": STT_OPTIONS,
        "llm": LLM_OPTIONS,
        "defaults": {"stt": default_stt, "llm": default_llm},
    }


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    stt_engine: str = Form("whisper"),
    llm_model: str = Form(""),
):
    stt_engine = (stt_engine or "whisper").strip().lower()
    if stt_engine not in {o["id"] for o in STT_OPTIONS}:
        raise HTTPException(400, f"Unknown STT engine: {stt_engine}")

    llm_model = (llm_model or os.getenv("LLM_MODEL") or LLM_OPTIONS[0]["id"]).strip()
    known = {o["id"] for o in LLM_OPTIONS}
    if llm_model not in known:
        # Allow custom id from .env / UI override
        pass

    raw_name = file.filename or "call.wav"
    ext = Path(raw_name).suffix.lower() or ".wav"
    if ext not in AUDIO_EXTS:
        raise HTTPException(400, f"Unsupported audio type: {ext}")

    job_id = uuid.uuid4().hex[:12]
    stem = f"{_safe_stem(raw_name)}_{job_id}"
    dest = UPLOAD_DIR / f"{stem}{ext}"
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty upload")
    dest.write_bytes(data)

    _set_job(
        job_id,
        status="queued",
        stage="queued",
        progress=0.0,
        message="Queued",
        file=dest.name,
        source_name=Path(raw_name).name,
        stt_engine=stt_engine,
        llm_model=llm_model,
        created_at=datetime.now(timezone.utc).isoformat(),
        result=None,
        error=None,
    )

    thread = threading.Thread(
        target=_run_pipeline,
        args=(job_id, dest, stt_engine, llm_model),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = _load_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return JSONResponse(job)


@app.get("/api/runs")
def list_runs():
    """Completed analysis runs for comparison (filename + STT/LLM)."""
    return {"runs": _list_runs()}


@app.get("/api/runs/{job_id}")
def get_run(job_id: str):
    job = _load_job(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(404, "Run not found")
    return JSONResponse(job)
