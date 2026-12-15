"""FastAPI: QACE secondary re-evaluation (BRD).

  Upload selected QACC sample → STT → LLM correct → AI parameter scoring
  → compare vs QACC → proposed revised score → optional QACE review.

  uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import statistics
import threading
import time
import traceback
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = ROOT / "frontend" / "dist"
load_dotenv(ROOT / ".env")

UPLOAD_DIR = ROOT / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR = ROOT / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
BATCHES_DIR = ROOT / "batches"
BATCHES_DIR.mkdir(parents=True, exist_ok=True)
STT_CACHE_DIR = ROOT / "stt_cache"
STT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
LLM_CACHE_DIR = ROOT / "llm_cache"
LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".amr", ".wma", ".webm"}

# Shown in Settings. Only whisper + local Qwen are selectable (UI lock); others are display-only.
STT_OPTIONS = [
    {
        "id": "whisper",
        "label": "Whisper large-v3",
        "detail": "Local faster-whisper · stereo L=Agent / R=Customer",
    },
    {"id": "moss", "label": "MOSS diarize", "detail": "Full-mix diarization (needs local MOSS weights)"},
    {"id": "wav2vec2", "label": "Wav2Vec2 Urdu", "detail": "Urdu CTC model"},
    {"id": "gemma", "label": "Gemma 4 E2B-IT", "detail": "Local multimodal ASR (needs local weights)"},
]

LLM_OPTIONS = [
    {
        "id": "qwen3.8:27b-iq4xs",
        "label": "Qwen3.8 27B IQ4_XS local (Ollama)",
        "backend": "ollama",
    },
    {"id": "qwen3:30b-a3b-instruct-2507-q4_K_M", "label": "Qwen3 30B local (Ollama)", "backend": "ollama"},
    {
        "id": "groq/qwen3.8-27b",
        "label": "Qwen3.8 27B (Groq cloud)",
        "backend": "openai",
        "api_base": "https://api.groq.com/openai/v1",
        "api_model": "qwen/qwen3.8-27b",
    },
    {
        "id": "gpt-4o-mini",
        "label": "GPT-4o mini (OpenAI)",
        "backend": "openai",
        "api_base": "https://api.openai.com/v1",
    },
    {
        "id": "gpt-4o",
        "label": "GPT-4o (OpenAI)",
        "backend": "openai",
        "api_base": "https://api.openai.com/v1",
    },
    {
        "id": "qwen/qwen3.8-27b",
        "label": "Qwen3.8 27B (OpenRouter)",
        "backend": "openrouter",
        "api_base": "https://openrouter.ai/api/v1",
    },
    {
        "id": "qwen/qwen3.6-27b",
        "label": "Qwen3.6 27B (OpenRouter)",
        "backend": "openrouter",
        "api_base": "https://openrouter.ai/api/v1",
    },
    {
        "id": "qwen/qwen3.5-27b",
        "label": "Qwen3.5 27B (OpenRouter)",
        "backend": "openrouter",
        "api_base": "https://openrouter.ai/api/v1",
    },
    {
        "id": "qwen/qwen3-30b-a3b-instruct-2507",
        "label": "Qwen3 30B (OpenRouter)",
        "backend": "openrouter",
        "api_base": "https://openrouter.ai/api/v1",
    },
    {
        "id": "qwen/qwen-2.5-72b-instruct",
        "label": "Qwen2.5 72B (OpenRouter)",
        "backend": "openrouter",
        "api_base": "https://openrouter.ai/api/v1",
    },
]

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_batches: dict[str, dict[str, Any]] = {}
_batches_lock = threading.Lock()
_asr_cache: dict[str, Any] = {}
_asr_lock = threading.Lock()

# Single global evaluation queue (single + batch share this; one active job).
_eval_queue: deque[str] = deque()
_eval_queue_lock = threading.Lock()
_eval_wake = threading.Event()
_eval_active_job_id: str | None = None
_eval_cancel_requested: set[str] = set()
_eval_purged: set[str] = set()
_eval_worker_started = False

app = FastAPI(title="QACE Call Re-Evaluation", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AccessGate(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if request.method == "OPTIONS" or not path.startswith("/api"):
            return await call_next(request)
        if path in {"/api/health", "/api/access", "/api/access/login"}:
            return await call_next(request)
        from api.access import enabled, session_user

        if not enabled():
            return await call_next(request)
        user = session_user(request.cookies.get("qoc_session"))
        if not user:
            return JSONResponse({"detail": "Sign in required"}, status_code=401)
        request.state.user = user
        if request.method == "POST" and path == "/api/access/logout":
            return await call_next(request)
        role = user.get("role") or "qa"
        if role == "admin":
            return await call_next(request)
        if request.method == "DELETE" or path == "/api/runs/delete":
            return JSONResponse({"detail": "An admin has to do that"}, status_code=403)
        if request.method != "GET" and (
            path.startswith("/api/criteria")
            or path.startswith("/api/script")
            or path.startswith("/api/access")
            or path.startswith("/api/agents")
            or path.startswith("/api/campaigns")
            or path.startswith("/api/teams")
        ):
            return JSONResponse({"detail": "An admin has to do that"}, status_code=403)
        if role == "supervisor" and request.method != "GET" and path in {
            "/api/analyze",
            "/api/analyze-batch",
        }:
            return JSONResponse({"detail": "A QA or admin uploads calls"}, status_code=403)
        if role in {"qa", "supervisor"}:
            return await call_next(request)
        notes = request.method == "PUT" and path.startswith("/api/runs/") and path.endswith("/notes")
        own_run = request.method == "GET" and path.startswith("/api/runs/") and path.count("/") == 3
        own_audio = request.method == "GET" and path.startswith("/api/runs/") and path.endswith("/audio") and path.count("/") == 4
        if notes or own_run or own_audio or (
            request.method == "GET"
            and (
                path in {"/api/runs", "/api/options", "/api/search", "/api/agents"}
                or path == "/api/dashboard"
                or path.startswith("/api/dashboard/")
            )
        ):
            return await call_next(request)
        return JSONResponse({"detail": "That is not open for this role"}, status_code=403)


app.add_middleware(AccessGate)


class ReviewBody(BaseModel):
    decision: str = Field(..., description="confirm|reject|correct")
    reviewer: str | None = None
    reason: str | None = None
    corrected_score: float | None = None


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_")
    return (stem or "call")[:80]


def _run_path(job_id: str) -> Path:
    return RUNS_DIR / f"{job_id}.json"


def _is_job_run_file(path: Path) -> bool:
    """Ignore non-job JSON dropped into runs/ (e.g. customers.json)."""
    return bool(re.fullmatch(r"[0-9a-f]{8,20}", path.stem, flags=re.IGNORECASE))


def _persist_job(job: dict[str, Any]) -> None:
    from copy import deepcopy

    from api.secretbox import seal_job

    path = _run_path(str(job["id"]))
    stored = seal_job(deepcopy(job))
    path.write_text(json.dumps(stored, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_job_disk(job_id: str) -> dict[str, Any] | None:
    path = _run_path(job_id)
    if not path.is_file():
        return None
    try:
        from api.secretbox import open_job

        data = open_job(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    data.setdefault("id", job_id)
    return data


def _load_job(job_id: str) -> dict[str, Any] | None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job and (job.get("pipeline") or job.get("status") not in {"queued", "running"}):
            return dict(job)
        # Memory miss, or queued/running stub without pipeline — prefer disk.
    data = _read_job_disk(job_id)
    if data is None:
        with _jobs_lock:
            job = _jobs.get(job_id)
            return dict(job) if job else None
    with _jobs_lock:
        mem = _jobs.get(job_id)
        if mem:
            # Disk is source of truth for durable fields; keep newer in-memory progress.
            merged = dict(data)
            merged.update(mem)
            # Never let a memory stub erase a durable pipeline from disk.
            if not merged.get("pipeline") and data.get("pipeline"):
                merged["pipeline"] = data["pipeline"]
            for key in ("source_name", "file", "call_id", "officer_id", "call_category", "batch_id"):
                if not merged.get(key) and data.get(key) is not None:
                    merged[key] = data[key]
            _jobs[job_id] = merged
            return dict(merged)
        _jobs[job_id] = data
        return dict(data)


def _set_job(job_id: str, **fields: Any) -> None:
    """Update job fields and persist. Always merge with disk so stubs can't wipe history."""
    with _eval_queue_lock:
        if job_id in _eval_purged:
            return
    disk = _read_job_disk(job_id)
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            job = dict(disk) if disk else {"id": job_id}
            job.setdefault("id", job_id)
            _jobs[job_id] = job
        elif disk:
            # Fill any durable fields missing from the in-memory stub.
            for key, val in disk.items():
                if key in {"updated_at"}:
                    continue
                if job.get(key) in (None, "", {}, []) and val not in (None, "", {}, []):
                    job[key] = val
            if not job.get("pipeline") and disk.get("pipeline"):
                job["pipeline"] = disk["pipeline"]
        job.update(fields)
        job["updated_at"] = datetime.now(timezone.utc).isoformat()
        snapshot = dict(job)
    try:
        _persist_job(snapshot)
    except OSError:
        pass


def _ai_highlights_from_reeval(reeval: dict[str, Any] | None) -> dict[str, Any]:
    """Positive / negative parameter points for MIS hover cards (from stored AI scores)."""
    reeval = reeval if isinstance(reeval, dict) else {}
    positive: list[dict[str, Any]] = []
    negative: list[dict[str, Any]] = []
    for cmp in reeval.get("comparisons") or []:
        if not isinstance(cmp, dict):
            continue
        outcome = str(cmp.get("ai_outcome") or "").strip().lower()
        name = str(cmp.get("name") or cmp.get("id") or "Parameter").strip()
        note = str(cmp.get("explanation") or cmp.get("evidence") or "").strip()
        if len(note) > 160:
            note = note[:157].rstrip() + "…"
        item = {
            "name": name,
            "outcome": outcome,
            "note": note,
            "score": cmp.get("ai_score"),
            "max_points": cmp.get("max_points"),
        }
        if outcome == "compliant":
            positive.append(item)
        elif outcome in {"non_compliant", "partial"}:
            negative.append(item)
    summary = str(((reeval.get("ai") or {}) if isinstance(reeval.get("ai"), dict) else {}).get("summary") or "").strip()
    if len(summary) > 280:
        summary = summary[:277].rstrip() + "…"
    return {
        "summary": summary,
        "positive": positive[:8],
        "negative": negative[:8],
    }


def _request_user(request: Request) -> dict[str, Any]:
    user = getattr(request.state, "user", None)
    return user if isinstance(user, dict) else {}


def _call_signals(data: dict[str, Any]) -> dict[str, Any]:
    from api.call_signals import read_signals

    result = data.get("result") if isinstance(data.get("result"), dict) else {}
    reeval = result.get("reevaluation") if isinstance(result.get("reevaluation"), dict) else {}
    insights = reeval.get("insights") if isinstance(reeval.get("insights"), dict) else {}
    return read_signals(str(result.get("dialogue") or ""), insights)


_HIDE_TEXT_KEYS = {
    "evidence",
    "explanation",
    "summary",
    "coaching",
    "script_note",
    "issue",
    "request",
    "commitment",
    "next_step",
    "call_nature",
    "exception_reason",
}


def _hide_shown_text(value: Any, key: str | None = None) -> Any:
    from pii_redact import hide_sensitive

    if isinstance(value, str):
        if key in _HIDE_TEXT_KEYS or key == "dialogue":
            return hide_sensitive(value)
        return value
    if isinstance(value, list):
        if key == "key_points":
            return [hide_sensitive(item) if isinstance(item, str) else item for item in value]
        return [_hide_shown_text(item) for item in value]
    if isinstance(value, dict):
        return {name: _hide_shown_text(item, name) for name, item in value.items()}
    return value


def _upload_path(job: dict[str, Any]) -> Path | None:
    name = Path(str(job.get("file") or "")).name
    if not name:
        return None
    path = (UPLOAD_DIR / name).resolve()
    if path.parent != UPLOAD_DIR.resolve() or not path.is_file():
        return None
    return path


def _present_job(job: dict[str, Any]) -> dict[str, Any]:
    """Add screen-only fields. The saved file stays unchanged."""
    from copy import deepcopy

    from api.metrics import call_handling_from_turns
    from api.script_check import check_script
    from llm_correct import parse_turns

    shown = deepcopy(job)
    result = shown.get("result")
    if not isinstance(result, dict):
        shown["has_audio"] = _upload_path(shown) is not None
        return shown
    dialogue = str(result.get("dialogue") or "")
    reeval = result.get("reevaluation")
    if isinstance(reeval, dict):
        insights = reeval.get("insights") if isinstance(reeval.get("insights"), dict) else {}
        merged = {**insights, **_call_signals(shown)}
        try:
            script = json.loads(SCRIPT_PATH.read_text(encoding="utf-8")) if SCRIPT_PATH.is_file() else {}
        except (OSError, ValueError):
            script = {}
        script_text = str(script.get("text") or "") if isinstance(script, dict) else ""
        checked = check_script(script_text, dialogue)
        if checked["script_adherence"] != "not_set":
            merged["script_adherence"] = checked["script_adherence"]
            merged["script_steps"] = checked["script_steps"]
        reeval["insights"] = merged
    turns = parse_turns(dialogue) if dialogue else []
    audio = _upload_path(shown)
    handling = call_handling_from_turns(turns, audio_path=audio, uploaded_at=None)
    if not handling.get("call_datetime"):
        handling["call_datetime"] = shown.get("created_at")
    timing = result.get("call_timing") if isinstance(result.get("call_timing"), dict) else {}
    result["call_timing"] = {
        **timing,
        "hold_time_s": handling.get("hold_time_s"),
        "silence_sec": handling.get("silent_break_total_s"),
        "call_datetime": handling.get("call_datetime"),
    }
    result["dialogue"] = dialogue
    shown["result"] = _hide_shown_text(result)
    shown["has_audio"] = audio is not None
    return shown


def _clean_officer(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text or text.lower() == "unknown":
        return None
    return text


def _job_officers(job: dict[str, Any]) -> set[str]:
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    reeval = result.get("reevaluation") if isinstance(result.get("reevaluation"), dict) else {}
    found: set[str] = set()
    for value in (
        job.get("officer_id"),
        job.get("officer_name"),
        reeval.get("officer_id"),
        reeval.get("officer_name"),
    ):
        text = str(value or "").strip().lower()
        if text and text != "unknown":
            found.add(text)
    return found


def _job_visible(job: dict[str, Any], user: dict[str, Any] | None) -> bool:
    if not user or user.get("role") != "agent":
        return True
    name = str(user.get("name") or "").strip().lower()
    return bool(name) and name in _job_officers(job)


def _agent_directory() -> dict[str, dict[str, str]]:
    from api.agents import list_agents

    return {row["name"].strip().lower(): row for row in list_agents() if row.get("name")}


def _list_runs(*, statuses: set[str] | None = None, user: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Session summaries. Default statuses={done} for MIS; UI may pass terminal set."""
    want = statuses or {"done"}
    directory = _agent_directory()
    items: list[dict[str, Any]] = []
    for path in RUNS_DIR.glob("*.json"):
        if not _is_job_run_file(path):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        status = str(data.get("status") or "")
        if status not in want:
            continue
        if not _job_visible(data, user):
            continue
        from api.secretbox import open_job

        data = open_job(data)
        result = data.get("result") or {}
        reeval = result.get("reevaluation") or {}
        source_name = (
            data.get("source_name")
            or result.get("source_name")
            or result.get("file")
            or data.get("file")
            or path.stem
        )
        classification_label = reeval.get("classification_label")
        if not classification_label:
            if status == "error":
                classification_label = data.get("message") or "Failed"
            elif status == "cancelled":
                classification_label = "Cancelled"
        items.append(
            {
                "id": data.get("id") or path.stem,
                "status": status,
                "source_name": source_name,
                "file": result.get("file") or data.get("file"),
                "call_id": reeval.get("call_id") or data.get("call_id"),
                "officer_id": _clean_officer(reeval.get("officer_id") or data.get("officer_id")),
                "officer_name": _clean_officer(reeval.get("officer_name") or data.get("officer_name")),
                "campaign": (
                    directory.get(
                        str(_clean_officer(reeval.get("officer_name") or data.get("officer_name") or data.get("officer_id")) or "").lower(),
                        {},
                    ).get("campaign")
                    or ""
                ),
                "team": (
                    directory.get(
                        str(_clean_officer(reeval.get("officer_name") or data.get("officer_name") or data.get("officer_id")) or "").lower(),
                        {},
                    ).get("team")
                    or ""
                ),
                "call_category": reeval.get("call_category") or data.get("call_category"),
                "product": (reeval.get("insights") or {}).get("product") if isinstance(reeval.get("insights"), dict) else None,
                "call_nature": (reeval.get("insights") or {}).get("call_nature") if isinstance(reeval.get("insights"), dict) else None,
                "sentiment": (reeval.get("insights") or {}).get("sentiment") if isinstance(reeval.get("insights"), dict) else None,
                "csat": (reeval.get("insights") or {}).get("csat") if isinstance(reeval.get("insights"), dict) else None,
                "fcr": (reeval.get("insights") or {}).get("fcr") if isinstance(reeval.get("insights"), dict) else None,
                "keywords": (reeval.get("insights") or {}).get("keywords") if isinstance(reeval.get("insights"), dict) else [],
                "coaching": (reeval.get("insights") or {}).get("coaching") if isinstance(reeval.get("insights"), dict) else "",
                "mood_drop": bool((reeval.get("insights") or {}).get("mood_drop")) if isinstance(reeval.get("insights"), dict) else False,
                "mood_drop_at": (reeval.get("insights") or {}).get("mood_drop_at") if isinstance(reeval.get("insights"), dict) else "",
                **_call_signals(data),
                "script_adherence": (reeval.get("insights") or {}).get("script_adherence") if isinstance(reeval.get("insights"), dict) else None,
                "notes": data.get("notes") or "",
                "stt_engine": result.get("stt_engine") or data.get("stt_engine"),
                "llm_model": result.get("llm_model") or data.get("llm_model"),
                "turn_count": result.get("turn_count"),
                "created_at": data.get("created_at"),
                "updated_at": data.get("updated_at"),
                "processing_seconds": data.get("processing_seconds")
                if data.get("processing_seconds") is not None
                else (result.get("processing_seconds") if isinstance(result, dict) else None),
                "processing_label": data.get("processing_label")
                or (
                    result.get("processing_label")
                    if isinstance(result, dict)
                    else None
                )
                or _fmt_duration(
                    float(data["processing_seconds"])
                    if data.get("processing_seconds") is not None
                    else None
                ),
                "classification": reeval.get("classification") or status,
                "classification_label": classification_label,
                "qacc_overall": (reeval.get("qacc") or {}).get("overall")
                if reeval
                else data.get("qacc_overall"),
                "ai_overall": (reeval.get("ai") or {}).get("overall"),
                "proposed_revised_score": reeval.get("proposed_revised_score"),
                "confirmed_score": reeval.get("confirmed_score"),
                "review_status": reeval.get("review_status"),
                "provisional": reeval.get("provisional"),
                "discrepancy_count": len(reeval.get("discrepancies") or []),
                "ai_highlights": _ai_highlights_from_reeval(reeval if isinstance(reeval, dict) else {}),
                "batch_id": data.get("batch_id"),
                "batch_index": data.get("batch_index"),
                "batch_total": data.get("batch_total"),
                "batch_label": (
                    f"Batch · {data.get('batch_index')}/{data.get('batch_total')}"
                    if data.get("batch_id") and data.get("batch_index") and data.get("batch_total")
                    else (f"Batch · {str(data.get('batch_id'))[:6]}" if data.get("batch_id") else None)
                ),
            }
        )
    items.sort(key=lambda r: r.get("updated_at") or r.get("created_at") or "", reverse=True)
    return items


def _job_cancelled(job_id: str) -> bool:
    with _eval_queue_lock:
        return job_id in _eval_cancel_requested or job_id in _eval_purged


def _request_cancel(job_id: str) -> None:
    with _eval_queue_lock:
        _eval_cancel_requested.add(job_id)
        try:
            while job_id in _eval_queue:
                _eval_queue.remove(job_id)
        except ValueError:
            pass
    _eval_wake.set()


def _dequeue_job(job_id: str) -> bool:
    with _eval_queue_lock:
        try:
            _eval_queue.remove(job_id)
            return True
        except ValueError:
            return False


def _queue_position(job_id: str) -> int | None:
    """1-based position among waiting+active; None if not in queue."""
    with _eval_queue_lock:
        active = _eval_active_job_id
        waiting = list(_eval_queue)
    if active == job_id:
        return 1
    try:
        return waiting.index(job_id) + (2 if active else 1)
    except ValueError:
        return None


def _enqueue_job(job_id: str) -> int:
    """Append job to the global FIFO queue; return 1-based queue position."""
    with _eval_queue_lock:
        _eval_purged.discard(job_id)
        _eval_cancel_requested.discard(job_id)
        if job_id not in _eval_queue and job_id != _eval_active_job_id:
            _eval_queue.append(job_id)
        active = _eval_active_job_id
        waiting = list(_eval_queue)
    _ensure_eval_worker()
    _eval_wake.set()
    if active == job_id:
        return 1
    try:
        return waiting.index(job_id) + (2 if active else 1)
    except ValueError:
        return len(waiting) + (1 if active else 0)


def _sync_batch_progress(batch_id: str | None) -> None:
    if not batch_id:
        return
    batch = _load_batch(batch_id)
    if not batch:
        return
    job_ids = [str(j) for j in (batch.get("job_ids") or [])]
    if not job_ids:
        return
    done = 0
    failed = 0
    cancelled = 0
    running = 0
    queued = 0
    current_job_id = None
    current_file = None
    for jid in job_ids:
        job = _load_job(jid)
        # Purged / deleted jobs no longer exist — treat as cancelled so the
        # batch can reach a terminal status instead of staying "queued" forever.
        if not job:
            cancelled += 1
            continue
        st = str(job.get("status") or "queued")
        if st == "done":
            done += 1
        elif st == "error":
            failed += 1
        elif st == "cancelled":
            cancelled += 1
        elif st == "running":
            running += 1
            current_job_id = jid
            current_file = job.get("source_name")
        else:
            queued += 1
            if current_job_id is None and queued == 1 and running == 0:
                current_job_id = jid
                current_file = job.get("source_name")
    total = len(job_ids)
    finished = done + failed + cancelled
    if finished >= total:
        if failed == 0 and cancelled == 0:
            status = "done"
        elif done == 0 and failed > 0:
            status = "error"
        else:
            status = "done_with_errors"
        message = f"Completed {finished}/{total}"
        if failed:
            message += f" ({failed} failed)"
        if cancelled:
            message += f" ({cancelled} cancelled)"
        _set_batch(
            batch_id,
            status=status,
            stage="done",
            progress=1.0,
            current_job_id=None,
            current_file=None,
            completed=finished,
            failed=failed,
            message=message,
        )
    else:
        _set_batch(
            batch_id,
            status="running" if running or finished else "queued",
            stage="running" if running else "queued",
            progress=round(finished / total, 3) if total else 1.0,
            current_job_id=current_job_id,
            current_file=current_file,
            completed=finished,
            failed=failed,
            message=(
                f"Processing {finished + 1}/{total}: {current_file}"
                if current_file
                else f"Queued {total} calls"
            ),
        )


def _session_summary_from_job(data: dict[str, Any]) -> dict[str, Any]:
    result = data.get("result") or {}
    reeval = result.get("reevaluation") or {}
    status = str(data.get("status") or "queued")
    source_name = (
        data.get("source_name")
        or result.get("source_name")
        or result.get("file")
        or data.get("file")
        or data.get("id")
    )
    classification_label = reeval.get("classification_label")
    if not classification_label:
        if status == "running":
            classification_label = data.get("message") or "Running"
        elif status == "queued":
            classification_label = data.get("message") or "Queued"
        elif status == "error":
            classification_label = data.get("message") or "Failed"
        elif status == "cancelled":
            classification_label = "Cancelled"
    batch_id = data.get("batch_id")
    batch_index = data.get("batch_index")
    batch_total = data.get("batch_total")
    batch_label = None
    if batch_id and batch_index and batch_total:
        batch_label = f"Batch · {batch_index}/{batch_total}"
    elif batch_id:
        batch_label = f"Batch · {str(batch_id)[:6]}"
    return {
        "id": data.get("id"),
        "status": status,
        "stage": data.get("stage"),
        "progress": data.get("progress"),
        "message": data.get("message"),
        "source_name": source_name,
        "file": result.get("file") or data.get("file"),
        "call_id": reeval.get("call_id") or data.get("call_id"),
        "officer_id": _clean_officer(reeval.get("officer_id") or data.get("officer_id")),
        "officer_name": _clean_officer(reeval.get("officer_name") or data.get("officer_name")),
        "call_category": reeval.get("call_category") or data.get("call_category"),
        "stt_engine": result.get("stt_engine") or data.get("stt_engine"),
        "llm_model": result.get("llm_model") or data.get("llm_model"),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "classification": reeval.get("classification") or status,
        "classification_label": classification_label,
        "qacc_overall": (reeval.get("qacc") or {}).get("overall")
        if reeval
        else data.get("qacc_overall"),
        "ai_overall": (reeval.get("ai") or {}).get("overall"),
        "proposed_revised_score": reeval.get("proposed_revised_score"),
        "confirmed_score": reeval.get("confirmed_score"),
        "review_status": reeval.get("review_status"),
        "provisional": reeval.get("provisional"),
        "discrepancy_count": len(reeval.get("discrepancies") or []),
        "batch_id": batch_id,
        "batch_index": batch_index,
        "batch_total": batch_total,
        "batch_label": batch_label,
        "queue_position": _queue_position(str(data.get("id") or "")),
    }


def _list_queue_sessions() -> list[dict[str, Any]]:
    """Active + waiting jobs in queue order."""
    with _eval_queue_lock:
        active = _eval_active_job_id
        waiting = list(_eval_queue)
    ordered: list[str] = []
    if active:
        ordered.append(active)
    for jid in waiting:
        if jid not in ordered:
            ordered.append(jid)

    # Also surface orphaned queued/running files not yet in memory queue
    on_disk: list[str] = []
    for path in RUNS_DIR.glob("*.json"):
        if not _is_job_run_file(path):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        st = str(data.get("status") or "")
        if st in {"queued", "running"} and path.stem not in ordered:
            on_disk.append(path.stem)

    items: list[dict[str, Any]] = []
    for jid in ordered + on_disk:
        job = _load_job(jid)
        if not job:
            continue
        st = str(job.get("status") or "")
        if st not in {"queued", "running"}:
            continue
        items.append(_session_summary_from_job(job))
    return items


def _fail_unrunnable_queue_job(job_id: str, job: dict[str, Any], *, reason: str) -> None:
    """Move a stuck queued/running job to error so it leaves the Queue tab."""
    batch_id = job.get("batch_id")
    _dequeue_job(job_id)
    _set_job(
        job_id,
        status="error",
        stage="error",
        progress=1.0,
        message=reason,
    )
    _sync_batch_progress(str(batch_id) if batch_id else None)


def _sweep_orphaned_queue_jobs() -> int:
    """Fail queued/running jobs that can never run (no pipeline payload)."""
    fixed = 0
    for path in RUNS_DIR.glob("*.json"):
        if not _is_job_run_file(path):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        jid = str(data.get("id") or path.stem)
        st = str(data.get("status") or "")
        if st not in {"queued", "running"}:
            continue
        pipeline = data.get("pipeline")
        if isinstance(pipeline, dict) and pipeline.get("audio_path"):
            continue
        _fail_unrunnable_queue_job(
            jid,
            data,
            reason="Missing pipeline payload — removed from queue",
        )
        fixed += 1
    return fixed


def _recover_eval_queue() -> None:
    """Re-queue interrupted jobs after process restart; fail unrunnable orphans."""
    _sweep_orphaned_queue_jobs()
    recovered: list[str] = []
    for path in RUNS_DIR.glob("*.json"):
        if not _is_job_run_file(path):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        jid = str(data.get("id") or path.stem)
        st = str(data.get("status") or "")
        pipeline = data.get("pipeline")
        if st == "running":
            # Worker died mid-flight — reset so it can run again.
            _set_job(
                jid,
                status="queued",
                stage="queued",
                progress=0.0,
                message="Re-queued after interruption",
            )
            st = "queued"
        if st == "queued" and isinstance(pipeline, dict) and pipeline.get("audio_path"):
            recovered.append(jid)
    for jid in recovered:
        _enqueue_job(jid)


def _ensure_eval_worker() -> None:
    global _eval_worker_started
    with _eval_queue_lock:
        if _eval_worker_started:
            return
        _eval_worker_started = True
    thread = threading.Thread(target=_eval_worker_loop, name="qace-eval-worker", daemon=True)
    thread.start()


def _eval_worker_loop() -> None:
    global _eval_active_job_id
    while True:
        job_id: str | None = None
        with _eval_queue_lock:
            while _eval_queue:
                candidate = _eval_queue.popleft()
                if candidate in _eval_cancel_requested or candidate in _eval_purged:
                    continue
                job_id = candidate
                _eval_active_job_id = candidate
                break
        if not job_id:
            _eval_wake.wait(timeout=1.0)
            _eval_wake.clear()
            continue

        job = _load_job(job_id) or {}
        pipeline = job.get("pipeline") if isinstance(job.get("pipeline"), dict) else None
        batch_id = job.get("batch_id")

        if _job_cancelled(job_id):
            with _eval_queue_lock:
                _eval_active_job_id = None
            _sync_batch_progress(str(batch_id) if batch_id else None)
            continue

        if not pipeline or not pipeline.get("audio_path"):
            # One disk reload in case memory only had a stub (avoids false failures).
            refreshed = _read_job_disk(job_id) or {}
            pipeline = refreshed.get("pipeline") if isinstance(refreshed.get("pipeline"), dict) else None
            if pipeline and pipeline.get("audio_path"):
                job = refreshed
                batch_id = job.get("batch_id") or batch_id
            else:
                _set_job(
                    job_id,
                    status="error",
                    stage="error",
                    progress=1.0,
                    message="Missing pipeline payload — cannot run queued job",
                )
                with _eval_queue_lock:
                    _eval_active_job_id = None
                _sync_batch_progress(str(batch_id) if batch_id else None)
                continue

        try:
            # Wall-clock processing only (excludes queue wait) for per-call / avg timing.
            _set_job(
                job_id,
                processing_started_at=datetime.now(timezone.utc).isoformat(),
            )
            _sync_batch_progress(str(batch_id) if batch_id else None)
            _run_pipeline(
                job_id=job_id,
                audio_path=Path(str(pipeline["audio_path"])),
                stt_engine=str(pipeline.get("stt_engine") or "whisper"),
                llm_model=str(pipeline.get("llm_model") or ""),
                call_id=str(pipeline.get("call_id") or job.get("call_id") or ""),
                officer_id=str(pipeline.get("officer_id") or job.get("officer_id") or ""),
                officer_name=str(
                    pipeline.get("officer_name") or job.get("officer_name") or ""
                ),
                call_category=str(pipeline.get("call_category") or job.get("call_category") or "inbound"),
                qacc_overall=pipeline.get("qacc_overall"),
                qacc_scores=pipeline.get("qacc_scores") or {},
                force_stt=bool(pipeline.get("force_stt")),
            )
        except Exception:
            if not _job_cancelled(job_id):
                _set_job(
                    job_id,
                    status="error",
                    stage="error",
                    progress=1.0,
                    message="Queue worker failed",
                    error=traceback.format_exc()[-2000:],
                )
        finally:
            with _eval_queue_lock:
                if _eval_active_job_id == job_id:
                    _eval_active_job_id = None
            if _job_cancelled(job_id) and job_id not in _eval_purged:
                # Soft-cancelled without purge yet
                cur = _load_job(job_id)
                if cur and cur.get("status") not in {"done", "error", "cancelled"}:
                    _set_job(
                        job_id,
                        status="cancelled",
                        stage="cancelled",
                        progress=1.0,
                        message="Cancelled",
                    )
            _sync_batch_progress(str(batch_id) if batch_id else None)
            _eval_wake.set()


def _get_asr(engine: str, model: str | None = None):
    key = f"{engine}:{model or 'default'}"
    with _asr_lock:
        if key in _asr_cache:
            return _asr_cache[key]

    import transcribe as tr

    tr.configure_output_dirs(engine, whisper_model=model or tr.WHISPER_MODEL)

    if engine != "whisper":
        raise RuntimeError(
            f"STT engine '{engine}' is not packaged in this deploy "
            "(production uses Whisper large-v3 only)."
        )
    asr = tr.WhisperTranscriber(model or tr.WHISPER_MODEL, tr.BATCH_SIZE_DEFAULT, tr.BEAMS_DEFAULT)
    asr.model_id = model or tr.WHISPER_MODEL

    with _asr_lock:
        _asr_cache[key] = asr
    return asr


def _env_flag(key: str, default: bool) -> bool:
    raw = (os.getenv(key) or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _gpu_model_policy() -> str:
    """
    swap     — unload Ollama before STT, release Whisper before LLM (default; required on A16 16GB).
    resident — keep both on GPU when VRAM allows (≥24GB); OOM falls back to swap.
    """
    raw = (os.getenv("GPU_MODEL_POLICY") or "swap").strip().lower()
    if raw in {"resident", "keep", "shared"}:
        return "resident"
    # Legacy knob: RELEASE_ASR_AFTER_STT=false implies resident-ish keep.
    if not _env_flag("RELEASE_ASR_AFTER_STT", True):
        return "resident"
    return "swap"


def _cuda_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    needles = (
        "out of memory",
        "cuda out of memory",
        "cudaerror",
        "insufficient memory",
        "not enough memory",
        "vram",
        "failed to allocate",
        "model requires more system memory",
    )
    if any(n in msg for n in needles):
        return True
    try:
        import torch

        return isinstance(exc, torch.cuda.OutOfMemoryError)
    except Exception:
        return False


def _release_asr(*, force: bool = False) -> None:
    """Free STT model GPU memory so the local LLM has the card to itself."""
    if not force and _gpu_model_policy() == "resident":
        return
    if not force and not _env_flag("RELEASE_ASR_AFTER_STT", True):
        return
    with _asr_lock:
        if not _asr_cache:
            return
        _asr_cache.clear()
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _unload_ollama_models(*, force: bool = False) -> float:
    """Evict idle Ollama models before STT claims the GPU. Returns seconds spent."""
    t0 = time.perf_counter()
    if not force and _gpu_model_policy() == "resident":
        return 0.0
    if not force and not _env_flag("RELEASE_ASR_AFTER_STT", True):
        return 0.0
    import urllib.request

    host = (os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    try:
        with urllib.request.urlopen(f"{host}/api/ps", timeout=5) as resp:
            loaded = json.loads(resp.read()).get("models") or []
        for m in loaded:
            body = json.dumps({"model": m.get("name"), "keep_alive": 0}).encode("utf-8")
            req = urllib.request.Request(
                f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"}
            )
            urllib.request.urlopen(req, timeout=30).read()
    except Exception:
        pass
    return round(time.perf_counter() - t0, 3)


def _parse_qacc_scores(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise HTTPException(400, f"qacc_scores must be JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise HTTPException(400, "qacc_scores must be a JSON object")
    return data


def _batch_path(batch_id: str) -> Path:
    return BATCHES_DIR / f"{batch_id}.json"


def _persist_batch(batch: dict[str, Any]) -> None:
    path = _batch_path(str(batch["id"]))
    path.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")


def _set_batch(batch_id: str, **fields: Any) -> None:
    with _batches_lock:
        batch = _batches.setdefault(batch_id, {"id": batch_id})
        batch.update(fields)
        batch["updated_at"] = datetime.now(timezone.utc).isoformat()
        snapshot = dict(batch)
    try:
        _persist_batch(snapshot)
    except OSError:
        pass


def _load_batch(batch_id: str) -> dict[str, Any] | None:
    with _batches_lock:
        batch = _batches.get(batch_id)
        if batch:
            return dict(batch)
    path = _batch_path(batch_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    data.setdefault("id", batch_id)
    with _batches_lock:
        _batches[batch_id] = data
    return dict(data)


def _parse_manifest(raw: str) -> dict[str, dict[str, Any]]:
    """Parse JSON array/object or CSV into filename → metadata map."""
    text = (raw or "").strip()
    if not text:
        return {}

    # JSON array or {filename: {...}}
    if text[0] in "[{":
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise HTTPException(400, f"manifest JSON invalid: {exc}") from exc
        rows: list[dict[str, Any]]
        if isinstance(data, dict):
            rows = [{"filename": k, **(v if isinstance(v, dict) else {})} for k, v in data.items()]
        elif isinstance(data, list):
            rows = [r for r in data if isinstance(r, dict)]
        else:
            raise HTTPException(400, "manifest must be a JSON array or object")
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            name = str(r.get("filename") or r.get("file") or r.get("source_name") or "").strip()
            if not name:
                continue
            out[Path(name).name.lower()] = r
        return out

    # CSV: filename,call_id,officer_id,call_category,qacc_overall,<param_id>...
    import csv
    from io import StringIO

    reader = csv.DictReader(StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(400, "manifest CSV has no header")
    out = {}
    meta_keys = {
        "filename",
        "file",
        "source_name",
        "call_id",
        "officer_id",
        "officer_name",
        "call_category",
        "qacc_overall",
    }
    for row in reader:
        name = (
            (row.get("filename") or row.get("file") or row.get("source_name") or "")
            .strip()
        )
        if not name:
            continue
        scores: dict[str, Any] = {}
        for k, v in row.items():
            if not k or k.strip().lower() in meta_keys:
                continue
            val = (v or "").strip()
            if val == "":
                continue
            try:
                scores[k.strip()] = float(val)
            except ValueError:
                scores[k.strip()] = val
        entry: dict[str, Any] = {
            "filename": Path(name).name,
            "call_id": (row.get("call_id") or "").strip(),
            "officer_id": (row.get("officer_id") or "").strip(),
            "officer_name": (row.get("officer_name") or "").strip(),
            "call_category": (row.get("call_category") or "").strip(),
        }
        overall_raw = (row.get("qacc_overall") or "").strip()
        if overall_raw != "":
            try:
                entry["qacc_overall"] = float(overall_raw)
            except ValueError as exc:
                raise HTTPException(400, f"Invalid qacc_overall for {name}") from exc
        if scores:
            entry["qacc_scores"] = scores
        out[Path(name).name.lower()] = entry
    return out


def _run_batch_queue(batch_id: str, queue: list[dict[str, Any]]) -> None:
    """Process sample calls one-by-one (GPU-safe sequential)."""
    total = len(queue)
    done = 0
    failed = 0
    _set_batch(batch_id, status="running", message=f"Processing 0/{total}")
    for item in queue:
        job_id = item["job_id"]
        _set_batch(
            batch_id,
            current_job_id=job_id,
            current_file=item.get("source_name"),
            message=f"Processing {done + 1}/{total}: {item.get('source_name')}",
            progress=round(done / total, 3) if total else 1.0,
        )
        try:
            _run_pipeline(
                job_id=job_id,
                audio_path=Path(item["audio_path"]),
                stt_engine=item["stt_engine"],
                llm_model=item["llm_model"],
                call_id=item["call_id"],
                officer_id=item["officer_id"],
                officer_name=str(item.get("officer_name") or ""),
                call_category=item["call_category"],
                qacc_overall=item.get("qacc_overall"),
                qacc_scores=item.get("qacc_scores") or {},
                force_stt=bool(item.get("force_stt")),
            )
            job = _load_job(job_id) or {}
            if job.get("status") == "error":
                failed += 1
        except Exception:
            failed += 1
            _set_job(
                job_id,
                status="error",
                stage="error",
                progress=1.0,
                message="Batch item failed",
                error=traceback.format_exc()[-2000:],
            )
        done += 1

    status = "done" if failed == 0 else ("done_with_errors" if done > failed else "error")
    _set_batch(
        batch_id,
        status=status,
        stage="done",
        progress=1.0,
        current_job_id=None,
        current_file=None,
        completed=done,
        failed=failed,
        message=f"Completed {done}/{total}" + (f" ({failed} failed)" if failed else ""),
    )


def _audio_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _stt_cache_key(audio_path: Path, stt_engine: str, whisper_model: str) -> str:
    """Cache key includes a settings fingerprint so tuning invalidates old STT."""
    import transcribe as tr

    digest = _audio_sha256(audio_path)
    settings = (
        f"v9-bleed-slice|max_speech={getattr(tr, 'WHISPER_MAX_SPEECH_S', '')}"
        f"|digit_gap={getattr(tr, 'DIGIT_MERGE_GAP_S', '')}"
        f"|beams={getattr(tr, 'BEAMS_DEFAULT', '')}"
        f"|cbeams={getattr(tr, 'CUSTOMER_BEAMS', '')}"
    )
    raw = f"{stt_engine}|{whisper_model}|{digest}|{settings}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _stt_cache_path(key: str) -> Path:
    return STT_CACHE_DIR / f"{key}.json"


def _load_stt_cache(key: str) -> dict[str, Any] | None:
    path = _stt_cache_path(key)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("turns"), list):
        return None
    return data


def _save_stt_cache(key: str, result: dict[str, Any], *, stt_engine: str, whisper_model: str) -> None:
    path = _stt_cache_path(key)
    payload = {
        "schema": "qoc_stt_cache_v1",
        "stt_engine": stt_engine,
        "whisper_model": whisper_model,
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "turns": result.get("turns") or [],
        "segments": result.get("segments") or [],
        "stats": result.get("stats") or {},
        "text": result.get("text") or "",
        "file": result.get("file"),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _turns_fingerprint(turns: list[dict[str, Any]]) -> str:
    """Stable hash of STT turns so LLM cache keys off transcript content."""
    slim = []
    for t in turns or []:
        slim.append(
            {
                "speaker": t.get("speaker"),
                "start": t.get("start"),
                "end": t.get("end"),
                "text": (t.get("text") or "").strip(),
            }
        )
    raw = json.dumps(slim, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _llm_cache_key(*, turns_fp: str, llm_model: str) -> str:
    """Invalidate when correction settings / glossary / model change."""
    backend = (os.getenv("LLM_BACKEND") or "ollama").strip().lower()
    # Local Ollama never masks; cloud follows PII_MASKING.
    pii_effective = "false" if backend == "ollama" else os.getenv("PII_MASKING", "true")
    settings = (
        f"v17-opening-grammar|backend={backend}"
        f"|chunk={os.getenv('LLM_CHUNK_TURNS', '6')}"
        f"|ctx={os.getenv('LLM_CONTEXT_TURNS', '4')}"
        f"|seed={os.getenv('LLM_SEED', '42')}"
        f"|recovery={os.getenv('LLM_STRUCTURED_RECOVERY', 'false')}"
        f"|pii={pii_effective}"
        f"|pii_names={os.getenv('PII_MASK_NAMES', 'true')}"
        f"|glossary={os.getenv('LLM_GLOSSARY', '')}"
    )
    raw = f"{llm_model}|{turns_fp}|{settings}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _llm_cache_path(key: str) -> Path:
    return LLM_CACHE_DIR / f"{key}.json"


def _load_llm_cache(key: str) -> dict[str, Any] | None:
    path = _llm_cache_path(key)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("corrected_turns"), list):
        return None
    return data


def _save_llm_cache(key: str, corrected: dict[str, Any], *, llm_model: str) -> None:
    path = _llm_cache_path(key)
    payload = {
        "schema": "qoc_llm_cache_v1",
        "llm_model": llm_model,
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "corrected_turns": corrected.get("corrected_turns") or [],
        "stats": corrected.get("stats") or {},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _validate_qacc_bounds(
    call_category: str, qacc_scores: dict[str, Any], qacc_overall: float | None
) -> None:
    """Reject scores above parameter max or overall outside 0–100."""
    from api.criteria import get_template

    if qacc_overall is not None and (qacc_overall < 0 or qacc_overall > 100):
        raise HTTPException(400, "qacc_overall must be between 0 and 100")
    try:
        template = get_template(call_category)
    except KeyError as exc:
        raise HTTPException(400, str(exc)) from exc
    max_by_id = {p["id"]: float(p["max_points"]) for p in template["parameters"]}
    for pid, val in (qacc_scores or {}).items():
        if pid not in max_by_id:
            continue
        score = val.get("score") if isinstance(val, dict) else val
        if score is None or (isinstance(score, str) and not str(score).strip()):
            continue
        try:
            num = float(score)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, f"Invalid score for {pid}") from exc
        if num < 0 or num > max_by_id[pid]:
            raise HTTPException(
                400,
                f"{pid} score {num} exceeds max {max_by_id[pid]}",
            )


def _require_complete_intake(
    *,
    label: str,
    call_id: str,
    officer_id: str,
    call_category: str,
    qacc_overall: float | None,
    qacc_scores: dict[str, Any],
    officer_name: str = "",
) -> None:
    """Category must be known. Original QACC scores stay optional."""
    from api.criteria import get_template

    del call_id, officer_id, officer_name, qacc_overall, qacc_scores
    try:
        get_template(call_category)
    except KeyError as exc:
        raise HTTPException(400, f"{label}: invalid call_category “{call_category}”") from exc


def _run_pipeline(
    job_id: str,
    audio_path: Path,
    stt_engine: str,
    llm_model: str,
    *,
    call_id: str,
    officer_id: str,
    call_category: str,
    qacc_overall: float | None,
    qacc_scores: dict[str, Any],
    force_stt: bool = False,
    officer_name: str = "",
) -> None:
    def _abort_if_cancelled() -> bool:
        if not _job_cancelled(job_id):
            return False
        if job_id not in _eval_purged:
            _set_job(
                job_id,
                status="cancelled",
                stage="cancelled",
                progress=1.0,
                message="Cancelled",
            )
        return True

    try:
        from api.reevaluation import reevaluate_call, validate_intake

        if _abort_if_cancelled():
            return

        blockers = validate_intake(
            has_audio=audio_path.is_file() and audio_path.stat().st_size > 0,
            call_category=call_category,
            qacc_scores=qacc_scores,
            qacc_overall=qacc_overall,
        )
        if blockers:
            _set_job(
                job_id,
                status="done",
                stage="done",
                progress=1.0,
                message="; ".join(blockers),
                result={
                    "file": audio_path.name,
                    "source_name": (_jobs.get(job_id) or {}).get("source_name") or audio_path.name,
                    "stt_engine": stt_engine,
                    "llm_model": llm_model,
                    "turn_count": 0,
                    "dialogue": "",
                    "reevaluation": {
                        "schema": "qace_reevaluation_v1",
                        "call_id": call_id,
                        "officer_id": officer_id,
                        "officer_name": (officer_name or "").strip() or None,
                        "call_category": call_category,
                        "classification": "unable_to_evaluate",
                        "classification_label": "Unable to evaluate",
                        "exception_reason": "; ".join(blockers),
                        "qacc": {"overall": qacc_overall, "parameter_scores": qacc_scores},
                        "ai": {"overall": None, "parameter_scores": {}},
                        "comparisons": [],
                        "discrepancies": [],
                        "proposed_revised_score": None,
                        "confirmed_score": None,
                        "review_status": "unable_to_evaluate",
                        "provisional": True,
                    },
                },
            )
            return

        if _abort_if_cancelled():
            return

        _set_job(job_id, status="running", stage="stt", progress=0.1, message="Transcribing…")

        import transcribe as tr
        from llm_correct import TranscriptCorrector, format_turns, write_corrected

        # Align backend / API base with selected model id (UI can override .env)
        known = next((o for o in LLM_OPTIONS if o["id"] == llm_model), None)
        if known:
            os.environ["LLM_BACKEND"] = str(known.get("backend") or "ollama")
            if known.get("api_base"):
                os.environ["LLM_API_BASE"] = str(known["api_base"])
            llm_model = str(known.get("api_model") or known["id"])
        elif llm_model.startswith(("gpt-", "o1", "o3", "o4")):
            os.environ["LLM_BACKEND"] = "openai"
            os.environ["LLM_API_BASE"] = "https://api.openai.com/v1"
        elif llm_model.startswith("groq/"):
            os.environ["LLM_BACKEND"] = "openai"
            os.environ["LLM_API_BASE"] = "https://api.groq.com/openai/v1"
            llm_model = llm_model.split("groq/", 1)[-1]
        elif llm_model.startswith("qwen/") or "/" in llm_model:
            os.environ["LLM_BACKEND"] = "openrouter"
            os.environ["LLM_API_BASE"] = "https://openrouter.ai/api/v1"
        elif ":" in llm_model:
            os.environ["LLM_BACKEND"] = "ollama"
        os.environ["LLM_MODEL"] = llm_model
        # Keep API base aligned when option did not set one explicitly
        if os.environ.get("LLM_BACKEND") == "openai":
            base = (os.getenv("LLM_API_BASE") or "").lower()
            if "openrouter" in base or not base:
                os.environ["LLM_API_BASE"] = "https://api.openai.com/v1"
        elif os.environ.get("LLM_BACKEND") == "openrouter":
            base = (os.getenv("LLM_API_BASE") or "").lower()
            if "openai.com" in base or "groq.com" in base or not base:
                os.environ["LLM_API_BASE"] = "https://openrouter.ai/api/v1"

        tr.configure_output_dirs(stt_engine, whisper_model=tr.WHISPER_MODEL)
        cache_key = _stt_cache_key(audio_path, stt_engine, tr.WHISPER_MODEL)
        cached = None if force_stt else _load_stt_cache(cache_key)
        stt_from_cache = False
        gpu_policy = _gpu_model_policy()
        stage_timing: dict[str, Any] = {
            "gpu_policy": gpu_policy,
            "stt_s": None,
            "llm_s": None,
            "score_s": None,
            "ollama_unload_s": 0.0,
            "stt_oom_fallback": False,
        }

        t_stt = time.perf_counter()
        if cached is not None:
            result = {
                "file": audio_path.name,
                "turns": cached.get("turns") or [],
                "segments": cached.get("segments") or [],
                "stats": cached.get("stats") or {},
                "text": cached.get("text") or "",
            }
            stt_from_cache = True
            _set_job(
                job_id,
                stage="stt",
                progress=0.4,
                message="STT cache hit — skipping Whisper…",
                stt_cache="hit",
            )
        else:
            keywords: list[str] = []
            if tr.KEYWORDS_FILE.exists():
                keywords = [
                    k.strip()
                    for k in tr.KEYWORDS_FILE.read_text(encoding="utf-8").splitlines()
                    if k.strip() and not k.startswith("#")
                ]

            def _run_whisper() -> dict[str, Any]:
                asr_local = _get_asr(stt_engine)
                return tr.process_file(
                    audio_path,
                    asr_local,
                    tr.TOP_DB_DEFAULT,
                    keywords,
                )

            # resident: leave Ollama loaded; swap: unload first.
            stage_timing["ollama_unload_s"] = _unload_ollama_models()
            try:
                result = _run_whisper()
            except Exception as stt_exc:
                if gpu_policy == "resident" and _cuda_oom_error(stt_exc):
                    print(
                        f"[gpu] resident OOM during STT — falling back to swap "
                        f"({stt_exc})"
                    )
                    stage_timing["stt_oom_fallback"] = True
                    stage_timing["gpu_policy"] = "resident→swap"
                    stage_timing["ollama_unload_s"] = round(
                        float(stage_timing["ollama_unload_s"] or 0)
                        + _unload_ollama_models(force=True),
                        3,
                    )
                    _release_asr(force=True)
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    result = _run_whisper()
                else:
                    raise
            try:
                _save_stt_cache(
                    cache_key, result, stt_engine=stt_engine, whisper_model=tr.WHISPER_MODEL
                )
            except OSError:
                pass
            _set_job(job_id, stt_cache="miss")
            # Under swap (or OOM fallback), free Whisper before LLM.
            if stage_timing["gpu_policy"] != "resident":
                _release_asr(force=True)
            else:
                # Keep ASR cached; drop local ref only.
                pass
        stage_timing["stt_s"] = round(time.perf_counter() - t_stt, 2)

        turns = result.get("turns") or []
        if _abort_if_cancelled():
            return
        _set_job(
            job_id,
            stage="llm",
            progress=0.45,
            message="Correcting dialogue…",
            stt_turns=len(turns),
            stt_cache="hit" if stt_from_cache else "miss",
        )

        t_llm = time.perf_counter()
        corrector = TranscriptCorrector(model=llm_model)
        if corrector.pii_masking:
            corrector.payload_log = RUNS_DIR / "cloud_payloads" / f"{job_id}.jsonl"
        turns_fp = _turns_fingerprint(turns)
        llm_key = _llm_cache_key(turns_fp=turns_fp, llm_model=llm_model)
        llm_cached = None if force_stt else _load_llm_cache(llm_key)
        llm_from_cache = False
        if llm_cached is not None:
            fixed = llm_cached.get("corrected_turns") or turns
            corrected = {
                "corrected_turns": fixed,
                "stats": llm_cached.get("stats") or {"cache": "hit"},
            }
            llm_from_cache = True
            _set_job(
                job_id,
                stage="llm",
                progress=0.65,
                message="LLM correction cache hit — skipping rewrite…",
                llm_cache="hit",
            )
        else:
            # If Whisper stayed resident and LLM OOMs, free ASR then retry once.
            try:
                corrected = corrector.correct_result(result)
            except Exception as llm_exc:
                if gpu_policy == "resident" and _cuda_oom_error(llm_exc):
                    print(f"[gpu] resident OOM during LLM — releasing ASR ({llm_exc})")
                    stage_timing["stt_oom_fallback"] = True
                    stage_timing["gpu_policy"] = "resident→swap"
                    _release_asr(force=True)
                    corrected = corrector.correct_result(result)
                else:
                    raise
            fixed = corrected.get("corrected_turns") or turns
            try:
                _save_llm_cache(llm_key, corrected, llm_model=llm_model)
            except OSError:
                pass
            _set_job(job_id, llm_cache="miss")
        write_corrected(tr.LLM_TXT_DIR / audio_path.stem, corrected, source_stem=audio_path.stem)
        stage_timing["llm_s"] = round(time.perf_counter() - t_llm, 2)

        if _abort_if_cancelled():
            return
        _set_job(job_id, stage="reevaluation", progress=0.7, message="QACE parameter scoring…")
        # correct_result() already detected names; a cache hit skipped it.
        if llm_from_cache:
            corrector.prime_pii(fixed)
        t_score = time.perf_counter()
        reevaluation = reevaluate_call(
            fixed,
            call_category=call_category,
            qacc_scores=qacc_scores,
            qacc_overall=qacc_overall,
            corrector=corrector,
            call_id=call_id,
            officer_id=officer_id,
            officer_name=officer_name,
            force_score=force_stt,
        )
        stage_timing["score_s"] = round(time.perf_counter() - t_score, 2)

        with _jobs_lock:
            meta = _jobs.get(job_id) or {}
            source_name = meta.get("source_name") or audio_path.name
            cache_flag = meta.get("stt_cache")
            llm_flag = meta.get("llm_cache")

        stt_flag = cache_flag or ("hit" if stt_from_cache else "miss")
        llm_flag = llm_flag or ("hit" if llm_from_cache else "miss")
        score_flag = reevaluation.get("score_cache") or "miss"
        cache_keys = {
            "stt": cache_key,
            "llm": llm_key,
            "score": reevaluation.get("score_cache_key"),
        }

        timing = _finalize_processing_fields(job_id)
        dialogue = format_turns(fixed)
        stt_stats = result.get("stats") if isinstance(result, dict) else {}
        if not isinstance(stt_stats, dict):
            stt_stats = {}
        call_timing = {
            "duration_sec": stt_stats.get("duration_sec"),
            "speech_sec": stt_stats.get("speech_sec"),
            "silence_pct": stt_stats.get("silence_pct"),
        }
        print(
            f"[timing] {audio_path.name}: total={timing.get('processing_seconds')}s "
            f"stt={stage_timing.get('stt_s')}s llm={stage_timing.get('llm_s')}s "
            f"score={stage_timing.get('score_s')}s unload={stage_timing.get('ollama_unload_s')}s "
            f"policy={stage_timing.get('gpu_policy')} "
            f"cache stt/llm/score={stt_flag}/{llm_flag}/{score_flag}"
        )
        _set_job(
            job_id,
            status="done",
            stage="done",
            progress=1.0,
            message=reevaluation.get("classification_label") or "Complete",
            cache_keys=cache_keys,
            stage_timing=stage_timing,
            **timing,
            result={
                "file": audio_path.name,
                "source_name": source_name,
                "stt_engine": stt_engine,
                "llm_model": llm_model,
                "stt_cache": stt_flag,
                "llm_cache": llm_flag,
                "score_cache": score_flag,
                "cache_keys": cache_keys,
                "dialogue": dialogue,
                "turn_count": len(fixed),
                "call_timing": call_timing,
                "reevaluation": reevaluation,
                # Keep light CX summary text from AI if present
                "bullets": [],
                "processing_seconds": timing.get("processing_seconds"),
                "processing_label": timing.get("processing_label"),
                "stage_timing": stage_timing,
            },
            audit={
                "criteria_version": reevaluation.get("criteria_version"),
                "classification": reevaluation.get("classification"),
                "processed_at": timing.get("processing_finished_at")
                or datetime.now(timezone.utc).isoformat(),
                "processing_seconds": timing.get("processing_seconds"),
                "processing_label": timing.get("processing_label"),
                "stage_timing": stage_timing,
                "stt_cache": stt_flag,
                "llm_cache": llm_flag,
                "score_cache": score_flag,
                "cache_keys": cache_keys,
                "pii_masking": {
                    "enabled": corrector.pii_masking,
                    "masked": corrector.redactor.stats(),
                },
            },
        )
    except Exception as exc:
        if _job_cancelled(job_id):
            return
        timing = _finalize_processing_fields(job_id)
        _set_job(
            job_id,
            status="error",
            stage="error",
            progress=1.0,
            message=str(exc),
            error=traceback.format_exc()[-2000:],
            **timing,
        )


@app.on_event("startup")
def _startup() -> None:
    """Start bundled Ollama if needed, then recover the eval queue."""
    try:
        from api.ollama_bundle import bootstrap_on_app_start

        bootstrap_on_app_start()
    except Exception:
        traceback.print_exc()
    _ensure_eval_worker()
    try:
        _recover_eval_queue()
    except Exception:
        traceback.print_exc()


@app.on_event("shutdown")
def _shutdown() -> None:
    try:
        from api.ollama_bundle import stop_if_started

        stop_if_started()
    except Exception:
        traceback.print_exc()


@app.get("/api/health")
def health():
    with _eval_queue_lock:
        active = _eval_active_job_id
        pending = len(_eval_queue)
    ollama: dict[str, Any] = {"configured": False}
    try:
        from api.ollama_bundle import is_ollama_up, model_present, ollama_base_url

        if (os.getenv("LLM_BACKEND") or "ollama").strip().lower() == "ollama":
            up = is_ollama_up()
            ollama = {
                "configured": True,
                "url": ollama_base_url(),
                "up": up,
                "model": os.getenv("LLM_MODEL", "qwen3.8:27b-iq4xs"),
                "model_ready": model_present() if up else False,
            }
    except Exception as exc:
        ollama = {"configured": True, "error": str(exc)}
    return {"ok": True, "eval_active": active, "eval_queued": pending, "ollama": ollama}


class LoginBody(BaseModel):
    name: str
    password: str


class AccessUserBody(BaseModel):
    name: str
    password: str
    role: str = "qa"


class AccessUserUpdate(BaseModel):
    name: str | None = None
    role: str | None = None
    password: str | None = None


class NotesBody(BaseModel):
    text: str = ""


class ScriptBody(BaseModel):
    text: str = ""


class AgentsBody(BaseModel):
    agents: list[dict[str, str]] = []


class NamesBody(BaseModel):
    names: list[str] = []


SCRIPT_PATH = ROOT / "config" / "script.json"


@app.get("/api/access")
def access_state(request: Request):
    from api.access import public_state

    return public_state(request.cookies.get("qoc_session"))


@app.post("/api/access/login")
def access_login(body: LoginBody, response: Response):
    from api.access import login, public_state

    token = login(body.name, body.password)
    if not token:
        raise HTTPException(401, "Name or password is wrong")
    response.set_cookie(
        "qoc_session",
        token,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 12,
    )
    return public_state(token)


@app.post("/api/access/logout")
def access_logout(request: Request, response: Response):
    from api.access import logout

    logout(request.cookies.get("qoc_session"))
    response.delete_cookie("qoc_session")
    return {"ok": True}


@app.get("/api/access/users")
def access_users(request: Request):
    from api.access import session_user, users_admin, users_public

    user = session_user(request.cookies.get("qoc_session"))
    if user and user.get("role") == "admin":
        return {"users": users_admin()}
    return {"users": users_public()}


@app.post("/api/access/users")
def access_add_user(body: AccessUserBody, request: Request):
    from api.access import add_user, enabled, session_user, users_admin

    if enabled():
        user = session_user(request.cookies.get("qoc_session"))
        if not user or user.get("role") != "admin":
            raise HTTPException(403, "An admin has to add people")
    role = "admin" if not enabled() else body.role
    try:
        add_user(body.name, body.password, role)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"users": users_admin()}


@app.patch("/api/access/users/{name}")
def access_update_user(name: str, body: AccessUserUpdate):
    from api.access import update_user, users_admin

    try:
        update_user(name, new_name=body.name, role=body.role, password=body.password)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"users": users_admin()}


@app.delete("/api/access/users/{name}")
def access_delete_user(name: str):
    from api.access import delete_user, users_admin

    try:
        delete_user(name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"users": users_admin()}


@app.get("/api/script")
def read_script():
    if not SCRIPT_PATH.is_file():
        return {"text": ""}
    try:
        data = json.loads(SCRIPT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"text": ""}
    return {"text": str((data or {}).get("text") or "") if isinstance(data, dict) else ""}


@app.put("/api/script")
def write_script(body: ScriptBody):
    SCRIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCRIPT_PATH.write_text(
        json.dumps({"text": body.text.strip()[:8000]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"text": body.text.strip()[:8000]}


@app.get("/api/agents")
def get_agents():
    from api.agents import list_agents, list_campaigns, list_teams

    return {"agents": list_agents(), "campaigns": list_campaigns(), "teams": list_teams()}


@app.put("/api/agents")
def put_agents(body: AgentsBody):
    from api.agents import list_campaigns, list_teams, save_agents

    return {"agents": save_agents(list(body.agents)), "campaigns": list_campaigns(), "teams": list_teams()}


@app.put("/api/campaigns")
def put_campaigns(body: NamesBody):
    from api.agents import save_names

    return save_names("campaigns", list(body.names))


@app.put("/api/teams")
def put_teams(body: NamesBody):
    from api.agents import save_names

    return save_names("teams", list(body.names))


@app.get("/api/search")
def search_calls(request: Request, q: str = ""):
    from api.secretbox import open_job

    needle = q.strip().lower()
    if len(needle) < 2:
        return {"ids": []}
    ids: list[str] = []
    for path in RUNS_DIR.glob("*.json"):
        if not _is_job_run_file(path):
            continue
        try:
            data = open_job(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not _job_visible(data, _request_user(request)):
            continue
        result = data.get("result") if isinstance(data.get("result"), dict) else {}
        reeval = result.get("reevaluation") if isinstance(result.get("reevaluation"), dict) else {}
        insights = reeval.get("insights") if isinstance(reeval.get("insights"), dict) else {}
        keywords = insights.get("keywords") if isinstance(insights.get("keywords"), list) else []
        blob = "\n".join(
            [
                str(data.get("source_name") or ""),
                str(data.get("notes") or ""),
                str(result.get("dialogue") or ""),
                str(insights.get("coaching") or ""),
                str(insights.get("call_nature") or ""),
                str(insights.get("product") or ""),
                " ".join(str(word) for word in keywords),
            ]
        ).lower()
        if needle in blob:
            ids.append(str(data.get("id") or path.stem))
    return {"ids": ids}


@app.put("/api/runs/{job_id}/notes")
def save_notes(request: Request, job_id: str, body: NotesBody):
    job = _load_job(job_id)
    if job is None or not _job_visible(job, _request_user(request)):
        raise HTTPException(404, "Run not found")
    note = body.text.strip()[:2000]
    with _jobs_lock:
        current = _jobs.get(job_id) or job
        current["notes"] = note
        _jobs[job_id] = current
        stored = dict(current)
    _persist_job(stored)
    return {"ok": True, "notes": note}


@app.get("/api/options")
def options():
    from api.criteria import CALL_CATEGORIES, get_store_meta, list_templates

    default_llm = os.getenv("LLM_MODEL", LLM_OPTIONS[0]["id"])
    meta = get_store_meta()
    return {
        "stt": STT_OPTIONS,
        "llm": LLM_OPTIONS,
        "call_categories": [
            {**c, "version": meta.get("version")} for c in CALL_CATEGORIES
        ],
        "criteria_meta": meta,
        "criteria_templates": [
            {
                "category": t["category"],
                "label": t["label"],
                "version": t["version"],
                "parameters": [
                    {
                        "id": p["id"],
                        "name": p["name"],
                        "max_points": p["max_points"],
                        "rule": p["rule"],
                        "allow_na": p.get("allow_na", False),
                    }
                    for p in t["parameters"]
                ],
            }
            for t in list_templates()
        ],
        "defaults": {"stt": "whisper", "llm": default_llm, "call_category": "inbound"},
    }


class CriteriaParamBody(BaseModel):
    name: str
    rule: str
    max_points: float
    allow_na: bool = False
    id: str | None = None


class CriteriaParamPatch(BaseModel):
    name: str | None = None
    rule: str | None = None
    max_points: float | None = None
    allow_na: bool | None = None


class CriteriaRuleReviewBody(BaseModel):
    name: str
    rule: str
    max_points: float = 10
    allow_na: bool = False


@app.get("/api/criteria")
def criteria_list():
    from api.criteria import get_store_meta, list_templates

    return {"meta": get_store_meta(), "templates": list_templates()}


@app.post("/api/criteria/{category}/parameters")
def criteria_add_parameter(category: str, body: CriteriaParamBody):
    from api.criteria import add_parameter

    try:
        return add_parameter(
            category,
            name=body.name,
            rule=body.rule,
            max_points=body.max_points,
            allow_na=body.allow_na,
            param_id=body.id,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.patch("/api/criteria/{category}/parameters/{param_id}")
def criteria_update_parameter(category: str, param_id: str, body: CriteriaParamPatch):
    from api.criteria import update_parameter

    try:
        return update_parameter(
            category,
            param_id,
            name=body.name,
            rule=body.rule,
            max_points=body.max_points,
            allow_na=body.allow_na,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/criteria/{category}/parameters/{param_id}")
def criteria_delete_parameter(category: str, param_id: str):
    from api.criteria import delete_parameter

    try:
        return delete_parameter(category, param_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/criteria/review-rule")
def criteria_review_rule(body: CriteriaRuleReviewBody):
    from api.criteria import review_parameter_rule

    return review_parameter_rule(
        name=body.name,
        rule=body.rule,
        max_points=body.max_points,
        allow_na=body.allow_na,
    )


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    stt_engine: str = Form("whisper"),
    llm_model: str = Form(""),
    call_id: str = Form(""),
    officer_id: str = Form(""),
    officer_name: str = Form(""),
    call_category: str = Form("inbound"),
    qacc_overall: str = Form(""),
    qacc_scores: str = Form("{}"),
    evaluation_date: str = Form(""),
    force_stt: str = Form("false"),
):
    """FR-01 intake: recording + QACC evaluation metadata for secondary re-eval."""
    stt_engine = (stt_engine or "whisper").strip().lower()
    if stt_engine not in {o["id"] for o in STT_OPTIONS}:
        raise HTTPException(400, f"Unknown STT engine: {stt_engine}")

    llm_model = (llm_model or os.getenv("LLM_MODEL") or LLM_OPTIONS[0]["id"]).strip()
    call_category = (call_category or "inbound").strip().lower()
    call_id = (call_id or "").strip() or Path(file.filename or "call").stem
    officer_id = (officer_id or "").strip()
    officer_name = (officer_name or "").strip()
    if officer_id.lower() == "unknown":
        officer_id = ""
    if not officer_name and not officer_id:
        raise HTTPException(400, "Enter the agent name")
    if not officer_id:
        officer_id = officer_name
    if not officer_name:
        officer_name = officer_id
    force = str(force_stt or "").strip().lower() in {"1", "true", "yes", "on"}

    overall: float | None = None
    if (qacc_overall or "").strip() != "":
        try:
            overall = float(qacc_overall)
        except ValueError as exc:
            raise HTTPException(400, "qacc_overall must be a number") from exc

    scores = _parse_qacc_scores(qacc_scores)
    _validate_qacc_bounds(call_category, scores, overall)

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

    pipeline = {
        "audio_path": str(dest),
        "stt_engine": stt_engine,
        "llm_model": llm_model,
        "call_id": call_id,
        "officer_id": officer_id,
        "officer_name": officer_name,
        "call_category": call_category,
        "qacc_overall": overall,
        "qacc_scores": scores,
        "force_stt": force,
    }
    # Ensure a prior delete of this id (extremely rare) can't block create persist.
    with _eval_queue_lock:
        _eval_purged.discard(job_id)
        _eval_cancel_requested.discard(job_id)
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
        call_id=call_id,
        officer_id=officer_id,
        officer_name=officer_name,
        call_category=call_category,
        evaluation_date=(evaluation_date or "").strip() or None,
        qacc_overall=overall,
        force_stt=force,
        pipeline=pipeline,
        created_at=datetime.now(timezone.utc).isoformat(),
        result=None,
        error=None,
    )
    position = _enqueue_job(job_id)
    return {
        "job_id": job_id,
        "queue_position": position,
        "message": "Queued" if position <= 1 else f"Queued — position {position}",
    }


@app.post("/api/analyze-batch")
async def analyze_batch(
    files: list[UploadFile] = File(...),
    manifest: str = Form(""),
    stt_engine: str = Form("whisper"),
    llm_model: str = Form(""),
    call_category: str = Form("inbound"),
    officer_id: str = Form(""),
    officer_name: str = Form(""),
    qacc_overall: str = Form(""),
    qacc_scores: str = Form("{}"),
    force_stt: str = Form("false"),
    require_complete_intake: str = Form("true"),
):
    """FR-01 batch intake: QACC sample package (many recordings + optional manifest)."""
    if not files:
        raise HTTPException(400, "Upload at least one audio file")

    stt_engine = (stt_engine or "whisper").strip().lower()
    if stt_engine not in {o["id"] for o in STT_OPTIONS}:
        raise HTTPException(400, f"Unknown STT engine: {stt_engine}")

    llm_model = (llm_model or os.getenv("LLM_MODEL") or LLM_OPTIONS[0]["id"]).strip()
    default_category = (call_category or "inbound").strip().lower()
    default_officer = (officer_id or "").strip()
    default_officer_name = (officer_name or "").strip()
    force = str(force_stt or "").strip().lower() in {"1", "true", "yes", "on"}
    strict = str(require_complete_intake or "true").strip().lower() in {"1", "true", "yes", "on"}

    default_overall: float | None = None
    if (qacc_overall or "").strip() != "":
        try:
            default_overall = float(qacc_overall)
        except ValueError as exc:
            raise HTTPException(400, "qacc_overall must be a number") from exc

    default_scores = _parse_qacc_scores(qacc_scores)
    by_name = _parse_manifest(manifest)
    has_manifest = bool((manifest or "").strip())

    if has_manifest and not by_name:
        raise HTTPException(400, "Manifest could not be parsed or has no rows")

    if strict and not has_manifest:
        _require_complete_intake(
            label="defaults",
            call_id="batch-default",
            officer_id=default_officer,
            officer_name=default_officer_name,
            call_category=default_category,
            qacc_overall=default_overall,
            qacc_scores=default_scores,
        )

    batch_id = uuid.uuid4().hex[:12]
    items_meta: list[dict[str, Any]] = []
    job_ids: list[str] = []
    total_files = len(files)

    for batch_index, upload in enumerate(files, start=1):
        raw_name = upload.filename or "call.wav"
        display = Path(raw_name).name
        ext = Path(display).suffix.lower() or ".wav"
        if ext not in AUDIO_EXTS:
            raise HTTPException(400, f"Unsupported audio type for {display}: {ext}")

        meta = by_name.get(display.lower()) or by_name.get(Path(display).stem.lower()) or {}
        if has_manifest and not meta:
            raise HTTPException(400, f"No manifest row for “{display}”")

        category = str(meta.get("call_category") or default_category).strip().lower()
        call_id = str(meta.get("call_id") or ("" if has_manifest else Path(display).stem)).strip()
        officer = str(meta.get("officer_id") or default_officer).strip()
        officer_nm = str(meta.get("officer_name") or default_officer_name).strip()
        if officer.lower() == "unknown":
            officer = ""
        if not officer and not officer_nm:
            raise HTTPException(400, f"Enter the agent name for {display}")
        if not officer:
            officer = officer_nm
        if not officer_nm:
            officer_nm = officer

        overall = default_overall
        if meta.get("qacc_overall") is not None and str(meta.get("qacc_overall")).strip() != "":
            try:
                overall = float(meta["qacc_overall"])
            except (TypeError, ValueError) as exc:
                raise HTTPException(400, f"Invalid qacc_overall for {display}") from exc

        scores = dict(default_scores)
        raw_scores = meta.get("qacc_scores")
        if isinstance(raw_scores, dict):
            scores.update(raw_scores)
        elif isinstance(raw_scores, str) and raw_scores.strip():
            scores.update(_parse_qacc_scores(raw_scores))
        # CSV flattens param columns into the row itself
        if has_manifest and meta:
            for k, v in meta.items():
                if k in {
                    "filename",
                    "file",
                    "source_name",
                    "call_id",
                    "officer_id",
                    "officer_name",
                    "call_category",
                    "qacc_overall",
                    "qacc_scores",
                }:
                    continue
                if v is None or (isinstance(v, str) and not str(v).strip()):
                    continue
                if k not in scores:
                    try:
                        scores[k] = float(v)
                    except (TypeError, ValueError):
                        scores[k] = v

        if strict:
            _require_complete_intake(
                label=display,
                call_id=call_id or Path(display).stem,
                officer_id=officer,
                officer_name=officer_nm,
                call_category=category,
                qacc_overall=overall,
                qacc_scores=scores,
            )
            if not call_id:
                call_id = Path(display).stem

        _validate_qacc_bounds(category, scores, overall)

        data = await upload.read()
        if not data:
            raise HTTPException(400, f"Empty upload: {display}")

        job_id = uuid.uuid4().hex[:12]
        stem = f"{_safe_stem(display)}_{job_id}"
        dest = UPLOAD_DIR / f"{stem}{ext}"
        dest.write_bytes(data)

        pipeline = {
            "audio_path": str(dest),
            "stt_engine": stt_engine,
            "llm_model": llm_model,
            "call_id": call_id,
            "officer_id": officer,
            "officer_name": officer_nm,
            "call_category": category,
            "qacc_overall": overall,
            "qacc_scores": scores,
            "force_stt": force,
        }
        _set_job(
            job_id,
            status="queued",
            stage="queued",
            progress=0.0,
            message=f"Queued · batch {batch_index}/{total_files}",
            file=dest.name,
            source_name=display,
            stt_engine=stt_engine,
            llm_model=llm_model,
            call_id=call_id,
            officer_id=officer,
            officer_name=officer_nm,
            call_category=category,
            qacc_overall=overall,
            force_stt=force,
            batch_id=batch_id,
            batch_index=batch_index,
            batch_total=total_files,
            pipeline=pipeline,
            created_at=datetime.now(timezone.utc).isoformat(),
            result=None,
            error=None,
        )
        job_ids.append(job_id)
        items_meta.append(
            {
                "job_id": job_id,
                "source_name": display,
                "call_id": call_id,
                "officer_id": officer,
                "officer_name": officer_nm,
                "call_category": category,
            }
        )

    _set_batch(
        batch_id,
        status="queued",
        stage="queued",
        progress=0.0,
        message=f"Queued {len(job_ids)} calls",
        total=len(job_ids),
        completed=0,
        failed=0,
        items=items_meta,
        job_ids=job_ids,
        stt_engine=stt_engine,
        llm_model=llm_model,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    for jid in job_ids:
        _enqueue_job(jid)
    _sync_batch_progress(batch_id)
    return {"batch_id": batch_id, "total": len(job_ids), "job_ids": job_ids}


@app.get("/api/batches/{batch_id}")
def batch_status(batch_id: str):
    batch = _load_batch(batch_id)
    if not batch:
        raise HTTPException(404, "Batch not found")
    # Recompute so purged jobs (missing on disk) flip the batch to terminal.
    _sync_batch_progress(batch_id)
    batch = _load_batch(batch_id) or batch
    items = []
    for job_id in batch.get("job_ids") or []:
        job = _load_job(str(job_id)) or {}
        items.append(
            {
                "job_id": job_id,
                "source_name": job.get("source_name") or job.get("file"),
                "call_id": job.get("call_id"),
                "status": job.get("status") or ("cancelled" if not job else None),
                "stage": job.get("stage"),
                "progress": job.get("progress"),
                "message": job.get("message"),
                "classification": ((job.get("result") or {}).get("reevaluation") or {}).get(
                    "classification"
                ),
            }
        )
    out = dict(batch)
    out["items"] = items
    return JSONResponse(out)


@app.get("/api/jobs/{job_id}")
def job_status(request: Request, job_id: str):
    job = _load_job(job_id)
    if not job or not _job_visible(job, _request_user(request)):
        raise HTTPException(404, "Job not found")
    return JSONResponse(_present_job(job))


@app.get("/api/runs")
def list_runs(request: Request):
    """Completed sessions (finished evaluations, failures, cancellations)."""
    return {
        "runs": _list_runs(statuses={"done", "error", "cancelled"}, user=_request_user(request)),
    }


@app.get("/api/queue")
def list_queue():
    """Global evaluation queue: running + waiting (single and batch share this)."""
    # Drop legacy/interrupted rows that can never run (stops endless UI polling).
    _sweep_orphaned_queue_jobs()
    items = _list_queue_sessions()
    with _eval_queue_lock:
        active = _eval_active_job_id
    return {
        "active_job_id": active,
        "count": len(items),
        "items": items,
    }


@app.get("/api/runs/{job_id}/audio")
def run_audio(request: Request, job_id: str):
    job = _load_job(job_id)
    path = _upload_path(job) if job and _job_visible(job, _request_user(request)) else None
    if path is None:
        raise HTTPException(404, "Recording not found")
    return FileResponse(path, filename=str(job.get("source_name") or path.name))


@app.get("/api/runs/{job_id}")
def get_run(request: Request, job_id: str):
    job = _load_job(job_id)
    if not job or not _job_visible(job, _request_user(request)):
        raise HTTPException(404, "Run not found")
    # Allow polling in-progress jobs from Sessions / Queue UI
    return JSONResponse(_present_job(job))


@app.post("/api/runs/{job_id}/review")
def review_run(job_id: str, body: ReviewBody):
    """FR-09 QACE confirm / reject / correct."""
    from api.reevaluation import apply_review

    job = _load_job(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(404, "Run not found")
    result = job.get("result") or {}
    reevaluation = result.get("reevaluation")
    if not isinstance(reevaluation, dict):
        raise HTTPException(400, "Run has no re-evaluation payload")
    try:
        updated = apply_review(
            reevaluation,
            decision=body.decision,
            reviewer=body.reviewer,
            reason=body.reason,
            corrected_score=body.corrected_score,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    result = dict(result)
    result["reevaluation"] = updated
    audit = list(job.get("audit_trail") or [])
    if job.get("audit"):
        audit.append(job["audit"])
    audit.append(
        {
            "event": "review",
            "decision": body.decision,
            "reviewer": body.reviewer,
            "at": datetime.now(timezone.utc).isoformat(),
            "confirmed_score": updated.get("confirmed_score"),
        }
    )
    _set_job(job_id, result=result, audit_trail=audit, message=updated.get("classification_label"))
    return JSONResponse(_load_job(job_id) or {"id": job_id, "result": result})


def _payload_log_path(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{6,32}", job_id or ""):
        raise HTTPException(400, "Invalid run id")
    return RUNS_DIR / "cloud_payloads" / f"{job_id}.jsonl"


def _request_purpose(messages: list[dict]) -> str:
    system = next((m.get("content") or "" for m in messages if m.get("role") == "system"), "")
    user = next((m.get("content") or "" for m in reversed(messages) if m.get("role") == "user"), "")
    if "QACE secondary call-quality evaluator" in system:
        return "QACE parameter scoring"
    if "QA analyst" in system:
        return "Call analysis"
    if user.startswith("Recover structured numeric values"):
        return "Structured-value recovery"
    return "Dialogue correction"


@app.get("/api/runs/{job_id}/cloud-payloads")
def cloud_payloads(job_id: str):
    """Exactly what was sent to the LLM for this run (already masked when enabled)."""
    path = _payload_log_path(job_id)
    job = _load_job(job_id) or {}
    requests: list[dict[str, Any]] = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            messages = entry.get("messages") or []
            entry["purpose"] = _request_purpose(messages)
            requests.append(entry)
    return {
        "id": job_id,
        "logged": path.is_file(),
        "pii_masking": (job.get("audit") or {}).get("pii_masking"),
        "requests": requests,
    }


def _safe_unlink(path: Path) -> bool:
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError:
        return False
    return False


def _resolve_cache_keys(job: dict[str, Any]) -> dict[str, str | None]:
    """Resolve STT/LLM/score cache keys from stored keys or reconstructable fields."""
    from api.secretbox import open_job

    open_job(job)
    result = job.get("result") or {}
    keys = dict(job.get("cache_keys") or result.get("cache_keys") or {})
    if isinstance(job.get("audit"), dict):
        for k, v in (job["audit"].get("cache_keys") or {}).items():
            keys.setdefault(k, v)

    upload_name = job.get("file") or result.get("file")
    stt_engine = job.get("stt_engine") or result.get("stt_engine") or "whisper"
    llm_model = job.get("llm_model") or result.get("llm_model") or ""
    upload_path = UPLOAD_DIR / str(upload_name) if upload_name else None

    stt_key = keys.get("stt")
    if not stt_key and upload_path and upload_path.is_file():
        try:
            import transcribe as tr

            stt_key = _stt_cache_key(upload_path, stt_engine, tr.WHISPER_MODEL)
        except Exception:
            stt_key = None

    llm_key = keys.get("llm")
    if not llm_key and stt_key:
        cached = _load_stt_cache(str(stt_key))
        if cached and llm_model:
            turns_fp = _turns_fingerprint(cached.get("turns") or [])
            llm_key = _llm_cache_key(turns_fp=turns_fp, llm_model=llm_model)

    score_key = keys.get("score") or (result.get("reevaluation") or {}).get("score_cache_key")
    if not score_key:
        dialogue = result.get("dialogue")
        category = (
            job.get("call_category")
            or (result.get("reevaluation") or {}).get("call_category")
            or "inbound"
        )
        if dialogue and llm_model:
            try:
                from api.criteria import get_template
                from api.reevaluation import _score_cache_key

                score_key = _score_cache_key(str(dialogue), get_template(category), llm_model)
            except Exception:
                score_key = None

    return {"stt": stt_key, "llm": llm_key, "score": score_key}


def _cache_keys_in_use(exclude_job_id: str | None = None) -> set[str]:
    """Cache key ids still referenced by other persisted runs (shared by audio content)."""
    used: set[str] = set()
    for path in RUNS_DIR.glob("*.json"):
        if not _is_job_run_file(path):
            continue
        if exclude_job_id and path.stem == exclude_job_id:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        keys = _resolve_cache_keys(data)
        for val in keys.values():
            if val:
                used.add(str(val))
    return used


def _upload_names_in_use(exclude_job_id: str | None = None) -> set[str]:
    """Upload filenames still referenced by other persisted runs."""
    used: set[str] = set()
    for path in RUNS_DIR.glob("*.json"):
        if not _is_job_run_file(path):
            continue
        if exclude_job_id and path.stem == exclude_job_id:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        result = data.get("result") or {}
        name = data.get("file") or result.get("file")
        if name:
            used.add(str(name))
    return used


def _purge_run_artifacts(job_id: str, job: dict[str, Any] | None = None) -> dict[str, Any]:
    """Delete run JSON + upload + STT/LLM/score caches + payloads + transcript outputs."""
    path = _run_path(job_id)
    if job is None:
        job = _load_job(job_id)
    if job is None and path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            job = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            job = {}
    job = job or {}
    result = job.get("result") or {}
    upload_name = job.get("file") or result.get("file")
    removed: dict[str, Any] = {"run": False, "upload": False, "caches": [], "outputs": [], "kept_shared": []}

    cache_keys = _resolve_cache_keys(job)
    in_use = _cache_keys_in_use(exclude_job_id=job_id)
    uploads_in_use = _upload_names_in_use(exclude_job_id=job_id)

    def _unlink_cache(kind: str, key: str | None, path: Path) -> None:
        if not key:
            return
        if key in in_use:
            removed["kept_shared"].append(f"{kind}:{key}")
            return
        if _safe_unlink(path):
            removed["caches"].append(f"{kind}:{key}")

    # STT cache by key + by matching stored audio filename (job-specific copy only)
    if cache_keys.get("stt"):
        _unlink_cache("stt", str(cache_keys["stt"]), _stt_cache_path(str(cache_keys["stt"])))
    if upload_name:
        for cache_path in STT_CACHE_DIR.glob("*.json"):
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("file") == upload_name:
                # Filename-tagged STT entry is specific to this upload; safe to drop.
                if _safe_unlink(cache_path):
                    removed["caches"].append(f"stt-file:{cache_path.stem}")

    if cache_keys.get("llm"):
        _unlink_cache("llm", str(cache_keys["llm"]), _llm_cache_path(str(cache_keys["llm"])))

    if cache_keys.get("score"):
        try:
            from api.reevaluation import SCORE_CACHE_DIR

            score_path = SCORE_CACHE_DIR / f"{cache_keys['score']}.json"
        except Exception:
            score_path = ROOT / "score_cache" / f"{cache_keys['score']}.json"
        _unlink_cache("score", str(cache_keys["score"]), score_path)

    if _safe_unlink(RUNS_DIR / "cloud_payloads" / f"{job_id}.jsonl"):
        removed["outputs"].append("cloud_payload")

    if upload_name:
        if str(upload_name) in uploads_in_use:
            removed["kept_shared"].append(f"upload:{upload_name}")
        else:
            up = UPLOAD_DIR / str(upload_name)
            try:
                if up.is_file() and up.resolve().parent == UPLOAD_DIR.resolve():
                    if _safe_unlink(up):
                        removed["upload"] = True
            except OSError:
                pass
            stem = Path(str(upload_name)).stem
            # STT / LLM transcript artifacts for this upload stem
            for folder in (
                ROOT / "stt_output" / "transcripts",
                ROOT / "llm_output" / "transcripts",
            ):
                if not folder.is_dir():
                    continue
                for artifact in folder.glob(f"{stem}.*"):
                    if _safe_unlink(artifact):
                        removed["outputs"].append(str(artifact.relative_to(ROOT)))

    if path.is_file():
        if not _safe_unlink(path):
            raise HTTPException(500, f"Could not delete run file for {job_id}")
        removed["run"] = True

    with _jobs_lock:
        _jobs.pop(job_id, None)

    # Drop job id from any batch manifests still on disk
    for batch_path in BATCHES_DIR.glob("*.json"):
        try:
            batch = json.loads(batch_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(batch, dict):
            continue
        changed = False
        job_ids = [j for j in (batch.get("job_ids") or []) if j != job_id]
        if job_ids != (batch.get("job_ids") or []):
            batch["job_ids"] = job_ids
            changed = True
        items = batch.get("items")
        if isinstance(items, list):
            filtered = [it for it in items if (it or {}).get("job_id") != job_id]
            if len(filtered) != len(items):
                batch["items"] = filtered
                changed = True
        if changed:
            try:
                batch_path.write_text(
                    json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except OSError:
                pass

    return removed


def _delete_one_run(job_id: str) -> dict[str, Any]:
    path = _run_path(job_id)
    job = _load_job(job_id)
    if not path.is_file() and not job:
        raise HTTPException(404, "Run not found")
    batch_id = (job or {}).get("batch_id")
    _request_cancel(job_id)
    with _eval_queue_lock:
        _eval_purged.add(job_id)
        if _eval_active_job_id == job_id:
            # Worker will notice cancel/purge and move on.
            pass
    _dequeue_job(job_id)
    removed = _purge_run_artifacts(job_id, job)
    with _jobs_lock:
        _jobs.pop(job_id, None)
    _sync_batch_progress(str(batch_id) if batch_id else None)
    return {"ok": True, "id": job_id, "removed": removed}


@app.delete("/api/runs/{job_id}")
def delete_run(job_id: str):
    return _delete_one_run(job_id)


class DeleteRunsBody(BaseModel):
    ids: list[str] = Field(default_factory=list)


@app.post("/api/runs/delete")
def delete_runs_bulk(body: DeleteRunsBody):
    """Delete multiple sessions in one request. Missing ids are skipped."""
    ids = [str(i).strip() for i in (body.ids or []) if str(i).strip()]
    # Preserve order, drop dupes
    seen: set[str] = set()
    ordered: list[str] = []
    for job_id in ids:
        if job_id in seen:
            continue
        seen.add(job_id)
        ordered.append(job_id)
    if not ordered:
        raise HTTPException(400, "No run ids provided")
    if len(ordered) > 200:
        raise HTTPException(400, "Too many ids (max 200)")

    deleted: list[str] = []
    missing: list[str] = []
    errors: list[dict[str, str]] = []
    for job_id in ordered:
        path = _run_path(job_id)
        job = _load_job(job_id)
        if not path.is_file() and not job:
            missing.append(job_id)
            continue
        try:
            _delete_one_run(job_id)
            deleted.append(job_id)
        except HTTPException as exc:
            if exc.status_code == 404:
                missing.append(job_id)
            else:
                errors.append({"id": job_id, "detail": str(exc.detail)})
        except Exception as exc:  # noqa: BLE001 — report per-id, keep going
            errors.append({"id": job_id, "detail": str(exc)})

    return {
        "ok": len(errors) == 0,
        "deleted": deleted,
        "missing": missing,
        "errors": errors,
        "count": len(deleted),
    }


def _parse_iso(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _sla_minutes() -> float:
    raw = (os.getenv("QACE_SLA_MINUTES") or "30").strip()
    try:
        mins = float(raw)
    except ValueError:
        mins = 30.0
    return max(1.0, mins)


def _tat_seconds(created_at: Any, updated_at: Any) -> float | None:
    start = _parse_iso(created_at)
    end = _parse_iso(updated_at)
    if not start or not end:
        return None
    secs = (end - start).total_seconds()
    if secs < 0:
        return None
    return secs


def _processing_seconds_for_job(job: dict[str, Any] | None) -> float | None:
    """Prefer explicit processing_* fields (excludes queue wait); else None."""
    if not job:
        return None
    raw = job.get("processing_seconds")
    if raw is not None:
        try:
            secs = float(raw)
            return secs if secs >= 0 else None
        except (TypeError, ValueError):
            pass
    started = _parse_iso(job.get("processing_started_at"))
    ended = _parse_iso(job.get("processing_finished_at") or job.get("updated_at"))
    if not started or not ended:
        return None
    secs = (ended - started).total_seconds()
    return secs if secs >= 0 else None


def _finalize_processing_fields(job_id: str) -> dict[str, Any]:
    """Stamp processing_finished_at + processing_seconds from worker start."""
    job = _load_job(job_id) or {}
    finished = datetime.now(timezone.utc).isoformat()
    started = _parse_iso(job.get("processing_started_at"))
    end = _parse_iso(finished)
    secs: float | None = None
    if started and end:
        secs = max(0.0, (end - started).total_seconds())
    fields: dict[str, Any] = {
        "processing_finished_at": finished,
        "processing_seconds": round(secs, 1) if secs is not None else None,
        "processing_label": _fmt_duration(secs),
    }
    return fields


def _fmt_duration(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    secs = int(round(seconds))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _build_mis_payload(user: dict[str, Any] | None = None) -> dict[str, Any]:
    """FR-12 MIS aggregates from persisted run JSON (no new scoring)."""
    from api.reevaluation import CLASSIFICATIONS

    runs = _list_runs(user=user)
    covered: set[str] = set()
    classifications: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    sentiments: Counter[str] = Counter()
    csat_counts: Counter[str] = Counter()
    fcr_counts: Counter[str] = Counter()
    param_disc: Counter[str] = Counter()
    job_status: Counter[str] = Counter()
    pending = 0
    with_disc = 0
    proposed_adj = 0
    confirmed_adj = 0
    unable = 0
    tat_secs: list[float] = []
    score_pairs: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for path in RUNS_DIR.glob("*.json"):
        if not _is_job_run_file(path):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not _job_visible(data, user):
            continue

        status = str(data.get("status") or "unknown")
        job_status[status] += 1
        if status != "done":
            continue
        covered.update(_job_officers(data))

        reeval = (data.get("result") or {}).get("reevaluation") or {}
        cls = reeval.get("classification") or "unknown"
        classifications[cls] += 1
        insights = reeval.get("insights") if isinstance(reeval.get("insights"), dict) else {}
        product = str(insights.get("product") or "").strip()
        if product and product.lower() not in {"unclear", "other"}:
            categories[product[:1].upper() + product[1:]] += 1
        sentiment = str(((reeval.get("insights") or {}).get("sentiment") or "")).strip().lower()
        if sentiment in {"pleasant", "neutral", "unpleasant"}:
            sentiments[sentiment] += 1
        csat = str(insights.get("csat") or "").strip().lower()
        if csat in {"high", "neutral", "low", "unclear"}:
            csat_counts["not clear" if csat == "unclear" else csat] += 1
        fcr = str(insights.get("fcr") or "").strip().lower()
        if fcr in {"yes", "no"}:
            fcr_counts["Yes" if fcr == "yes" else "No"] += 1
        discs = reeval.get("discrepancies") or []
        if discs:
            with_disc += 1
        for d in discs:
            param_disc[str(d.get("name") or d.get("id") or "param")] += 1
        if reeval.get("review_status") in {"pending_review", "proposed"} and cls == "pending_review":
            pending += 1
        elif reeval.get("provisional") and cls in {
            "discrepancy_score_impact",
            "discrepancy_no_score_impact",
            "pending_review",
        }:
            pending += 1
        if cls == "unable_to_evaluate":
            unable += 1
        if reeval.get("score_impact") and reeval.get("proposed_revised_score") is not None:
            proposed_adj += 1
        if reeval.get("confirmed_score") is not None and not reeval.get("provisional"):
            q = (reeval.get("qacc") or {}).get("overall")
            if q is not None and abs(float(reeval["confirmed_score"]) - float(q)) >= 0.5:
                confirmed_adj += 1

        qacc = (reeval.get("qacc") or {}).get("overall")
        ai = (reeval.get("ai") or {}).get("overall")
        delta = None
        if qacc is not None and ai is not None:
            try:
                delta = round(float(ai) - float(qacc), 1)
            except (TypeError, ValueError):
                delta = None

        created_at = data.get("created_at")
        updated_at = data.get("updated_at")
        # Prefer pure processing time (excludes batch queue wait); fall back to wall TAT.
        proc = _processing_seconds_for_job(data)
        wall = _tat_seconds(created_at, updated_at)
        tat = proc if proc is not None else wall
        if tat is not None:
            tat_secs.append(tat)

        run_id = data.get("id") or path.stem
        call_id = reeval.get("call_id") or data.get("call_id")
        source_name = (
            data.get("source_name")
            or (data.get("result") or {}).get("source_name")
            or data.get("file")
            or path.stem
        )
        cls_label = reeval.get("classification_label") or CLASSIFICATIONS.get(
            cls, str(cls).replace("_", " ").strip().title()
        )
        pair = {
            "id": run_id,
            "call_id": call_id,
            "source_name": source_name,
            "officer_id": _clean_officer(reeval.get("officer_id") or data.get("officer_id")),
            "officer_name": _clean_officer(reeval.get("officer_name") or data.get("officer_name")),
            "call_category": reeval.get("call_category") or data.get("call_category"),
            "qacc_overall": qacc,
            "ai_overall": ai,
            "delta": delta,
            "classification": cls,
            "classification_label": cls_label,
            "discrepancy_count": len(discs),
            "review_status": reeval.get("review_status"),
            "proposed_revised_score": reeval.get("proposed_revised_score"),
            "confirmed_score": reeval.get("confirmed_score"),
            "tat_seconds": round(tat, 1) if tat is not None else None,
            "tat_label": _fmt_duration(tat),
            "processing_seconds": round(proc, 1) if proc is not None else None,
            "processing_label": _fmt_duration(proc) if proc is not None else None,
            "queue_wait_seconds": (
                round(wall - proc, 1)
                if wall is not None and proc is not None and wall >= proc
                else None
            ),
            "created_at": created_at,
            "updated_at": updated_at,
        }
        if qacc is not None and ai is not None:
            score_pairs.append(pair)
        detail_rows.append(pair)

    total = len(runs)
    sla_mins = _sla_minutes()
    sla_secs = sla_mins * 60.0
    within = sum(1 for s in tat_secs if s <= sla_secs)
    tat_count = len(tat_secs)
    avg_tat = statistics.mean(tat_secs) if tat_secs else None
    med_tat = statistics.median(tat_secs) if tat_secs else None
    p90_tat = (
        statistics.quantiles(tat_secs, n=10)[8]
        if len(tat_secs) >= 10
        else (sorted(tat_secs)[int(0.9 * (len(tat_secs) - 1))] if tat_secs else None)
    )

    class_breakdown = [
        {
            "key": k,
            "label": CLASSIFICATIONS.get(k, k.replace("_", " ").strip().title()),
            "count": v,
            "pct": round(100.0 * v / total, 1) if total else 0.0,
        }
        for k, v in classifications.most_common()
    ]
    status_mix = [
        {
            "key": k,
            "label": k.replace("_", " ").strip().title(),
            "count": v,
            "pct": round(100.0 * v / sum(job_status.values()), 1) if job_status else 0.0,
        }
        for k, v in job_status.most_common()
    ]

    score_pairs.sort(key=lambda r: abs(float(r["delta"] or 0)), reverse=True)
    detail_rows.sort(key=lambda r: r.get("updated_at") or r.get("created_at") or "", reverse=True)

    return {
        "totals": {
            "received": total,
            "evaluated": total - unable,
            "unable_to_evaluate": unable,
            "with_discrepancies": with_disc,
            "discrepancy_rate_pct": round(100.0 * with_disc / total, 1) if total else 0,
            "pending_review": pending,
            "proposed_adjustments": proposed_adj,
            "confirmed_adjustments": confirmed_adj,
        },
        "tat": {
            "sla_minutes": sla_mins,
            "sample_count": tat_count,
            "avg_seconds": round(avg_tat, 1) if avg_tat is not None else None,
            "median_seconds": round(med_tat, 1) if med_tat is not None else None,
            "p90_seconds": round(p90_tat, 1) if p90_tat is not None else None,
            "avg_label": _fmt_duration(avg_tat),
            "median_label": _fmt_duration(med_tat),
            "p90_label": _fmt_duration(p90_tat),
            "within_sla_count": within,
            "within_sla_pct": round(100.0 * within / tat_count, 1) if tat_count else 0.0,
        },
        "status_mix": status_mix,
        "classification_breakdown": [
            {"label": x["label"], "count": x["count"], "pct": x["pct"], "key": x["key"]}
            for x in class_breakdown
        ],
        "category_breakdown": [
            {"label": k, "count": v} for k, v in categories.most_common()
        ],
        "sentiment_breakdown": [
            {"label": k[:1].upper() + k[1:], "count": v} for k, v in sentiments.most_common()
        ],
        "csat_breakdown": [
            {
                "label": "Not clear" if k == "not clear" else k[:1].upper() + k[1:],
                "count": v,
            }
            for k, v in csat_counts.most_common()
        ],
        "fcr_breakdown": [
            {"label": k, "count": v} for k, v in fcr_counts.most_common()
        ],
        "parameter_discrepancies": [
            {"label": k, "count": v} for k, v in param_disc.most_common(12)
        ],
        "score_pairs": score_pairs,
        "detail_rows": detail_rows,
        "recent": runs,
        "agent_coverage": _agent_coverage(covered, user),
    }


def _agent_coverage(covered: set[str], user: dict[str, Any] | None) -> dict[str, Any] | None:
    if user and user.get("role") == "agent":
        return None
    from api.agents import list_agents

    roster = list_agents()
    missing = [
        agent
        for agent in roster
        if agent["name"].strip().lower() not in covered
        and agent["id"].strip().lower() not in covered
    ]
    return {"listed": len(roster), "missing": missing}


@app.get("/api/dashboard")
def dashboard(request: Request):
    """FR-12 / success measures MIS for secondary evaluation."""
    payload = _build_mis_payload(_request_user(request))
    return {
        "totals": payload["totals"],
        "tat": payload["tat"],
        "status_mix": payload["status_mix"],
        "classification_breakdown": payload["classification_breakdown"],
        "category_breakdown": payload["category_breakdown"],
        "sentiment_breakdown": payload["sentiment_breakdown"],
        "csat_breakdown": payload["csat_breakdown"],
        "fcr_breakdown": payload["fcr_breakdown"],
        "parameter_discrepancies": payload["parameter_discrepancies"],
        "score_pairs": payload["score_pairs"][:100],
        "recent": payload["recent"],
        "agent_coverage": payload.get("agent_coverage"),
    }


def _frontend_index() -> Path:
    return FRONTEND_DIST / "index.html"


def _serve_frontend_file(full_path: str) -> FileResponse:
    """Serve a built SPA asset, or index.html for client-side routes."""
    index = _frontend_index()
    if not index.is_file():
        raise HTTPException(
            503,
            "Frontend not built. From repo root: cd frontend && npm run build",
        )
    # Never shadow API (defensive — API routes are registered first).
    rel = (full_path or "").lstrip("/")
    if rel == "api" or rel.startswith("api/"):
        raise HTTPException(404, "Not found")
    if rel:
        candidate = (FRONTEND_DIST / rel).resolve()
        try:
            candidate.relative_to(FRONTEND_DIST.resolve())
        except ValueError as exc:
            raise HTTPException(404, "Not found") from exc
        if candidate.is_file():
            return FileResponse(candidate)
    return FileResponse(index, headers={"Cache-Control": "no-store"})


# Production UI: `npm run build` → frontend/dist, served by the same uvicorn process.
if (FRONTEND_DIST / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST / "assets")),
        name="frontend-assets",
    )


@app.get("/")
def serve_spa_root():
    return _serve_frontend_file("")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    return _serve_frontend_file(full_path)
