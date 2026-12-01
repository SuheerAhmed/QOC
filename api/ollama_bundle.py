"""Start/stop the repo-bundled Ollama so uvicorn alone is enough for local LLM."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OLLAMA_DIR = ROOT / "ollama"
OLLAMA_EXE = OLLAMA_DIR / "ollama.exe"
OLLAMA_MODELS = OLLAMA_DIR / "models"
PID_FILE = OLLAMA_DIR / "ollama.pid"
LOG_OUT = OLLAMA_DIR / "ollama-serve.log"
LOG_ERR = OLLAMA_DIR / "ollama-serve.err.log"
MODELFILE = ROOT / "models" / "qwen3.8-27b-iq4xs" / "Modelfile"
GGUF = ROOT / "models" / "qwen3.8-27b-iq4xs" / "Qwen3.8-27B-IQ4_XS.gguf"

_proc: subprocess.Popen[Any] | None = None
_started_by_us = False
_lock = threading.Lock()


def _truthy(name: str, default: str = "true") -> bool:
    return (os.getenv(name, default) or default).strip().lower() not in ("0", "false", "no", "off")


def ollama_base_url() -> str:
    raw = (os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").strip().rstrip("/")
    if not raw.startswith("http"):
        raw = f"http://{raw}"
    return raw


def ollama_bind_host() -> str:
    """Host:port for the server process (OLLAMA_HOST without scheme)."""
    return ollama_base_url().removeprefix("http://").removeprefix("https://")


def is_ollama_up(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{ollama_base_url()}/api/tags", timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        return False


def list_tags() -> list[str]:
    try:
        with urllib.request.urlopen(f"{ollama_base_url()}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(m.get("name") or "") for m in (data.get("models") or [])]
    except Exception:
        return []


def model_present(tag: str | None = None) -> bool:
    want = (tag or os.getenv("LLM_MODEL") or "qwen3.8:27b-iq4xs").strip()
    names = list_tags()
    if want in names:
        return True
    # Ollama sometimes lists with :latest or bare name
    return any(n == want or n.startswith(want + ":") or want.startswith(n + ":") for n in names if n)


def _write_pid(pid: int) -> None:
    try:
        PID_FILE.write_text(str(pid), encoding="ascii")
    except OSError:
        pass


def _clear_pid() -> None:
    try:
        if PID_FILE.is_file():
            PID_FILE.unlink()
    except OSError:
        pass


def _popen_env() -> dict[str, str]:
    env = os.environ.copy()
    OLLAMA_MODELS.mkdir(parents=True, exist_ok=True)
    env["OLLAMA_MODELS"] = str(OLLAMA_MODELS.resolve())
    env["OLLAMA_HOST"] = ollama_bind_host()
    # Prefer bundled exe on PATH for child helpers.
    env["PATH"] = str(OLLAMA_DIR.resolve()) + os.pathsep + env.get("PATH", "")
    return env


def start_bundled_ollama(wait_s: float = 45.0) -> bool:
    """Start ollama\\ollama.exe serve if nothing is listening. Returns True if API is up."""
    global _proc, _started_by_us

    if is_ollama_up():
        print(f"[ollama] already reachable at {ollama_base_url()}")
        return True

    if not OLLAMA_EXE.is_file():
        print(f"[ollama] bundled exe missing at {OLLAMA_EXE}; start skipped")
        return False

    with _lock:
        if is_ollama_up():
            return True
        print(f"[ollama] starting bundled server → {ollama_base_url()}")
        print(f"[ollama]   exe={OLLAMA_EXE}")
        print(f"[ollama]   OLLAMA_MODELS={OLLAMA_MODELS}")
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        out = open(LOG_OUT, "a", encoding="utf-8", errors="replace")
        err = open(LOG_ERR, "a", encoding="utf-8", errors="replace")
        try:
            _proc = subprocess.Popen(
                [str(OLLAMA_EXE), "serve"],
                cwd=str(OLLAMA_DIR),
                env=_popen_env(),
                stdout=out,
                stderr=err,
                creationflags=creationflags,
            )
        except OSError as exc:
            out.close()
            err.close()
            print(f"[ollama] failed to spawn: {exc}")
            return False
        _started_by_us = True
        _write_pid(_proc.pid)

    deadline = time.time() + wait_s
    while time.time() < deadline:
        if _proc is not None and _proc.poll() is not None:
            print(f"[ollama] serve exited early (code {_proc.returncode}); see {LOG_ERR}")
            _started_by_us = False
            _clear_pid()
            return False
        if is_ollama_up():
            print(f"[ollama] ready at {ollama_base_url()} (pid {_proc.pid if _proc else '?'})")
            return True
        time.sleep(0.4)

    print(f"[ollama] timed out waiting for {ollama_base_url()}; see {LOG_OUT} / {LOG_ERR}")
    return False


def _ensure_model_worker(tag: str) -> None:
    if model_present(tag):
        print(f"[ollama] model present: {tag}")
        return
    if not MODELFILE.is_file() or not GGUF.is_file():
        print(
            f"[ollama] model {tag!r} missing and local GGUF/Modelfile not found — "
            "run .\\ollama\\ensure-model.ps1 after placing weights"
        )
        return
    print(f"[ollama] registering {tag} from local Modelfile (offline; may take several minutes)…")
    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        proc = subprocess.run(
            [str(OLLAMA_EXE), "create", tag, "-f", str(MODELFILE)],
            cwd=str(MODELFILE.parent),
            env=_popen_env(),
            capture_output=True,
            text=True,
            creationflags=creationflags,
            timeout=60 * 60,
        )
        if proc.returncode == 0:
            print(f"[ollama] model ready: {tag}")
        else:
            print(f"[ollama] create failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")
    except Exception as exc:
        print(f"[ollama] create error: {exc}")


def ensure_model_async(tag: str | None = None) -> None:
    """If the configured tag is missing, import from local GGUF in a background thread."""
    want = (tag or os.getenv("LLM_MODEL") or "qwen3.8:27b-iq4xs").strip()
    if not is_ollama_up():
        return
    if model_present(want):
        print(f"[ollama] model present: {want}")
        return
    t = threading.Thread(target=_ensure_model_worker, args=(want,), name="ollama-ensure-model", daemon=True)
    t.start()


def stop_if_started() -> None:
    """Stop only the process we spawned (leave system/foreign Ollama alone)."""
    global _proc, _started_by_us
    with _lock:
        if not _started_by_us or _proc is None:
            return
        print(f"[ollama] stopping bundled server (pid {_proc.pid})")
        try:
            _proc.terminate()
            try:
                _proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                _proc.kill()
        except Exception as exc:
            print(f"[ollama] stop warning: {exc}")
        _proc = None
        _started_by_us = False
        _clear_pid()


def bootstrap_on_app_start() -> None:
    """Called from FastAPI startup when LLM_BACKEND=ollama."""
    if not _truthy("OLLAMA_AUTOSTART", "true"):
        print("[ollama] OLLAMA_AUTOSTART disabled")
        return
    backend = (os.getenv("LLM_BACKEND") or "ollama").strip().lower()
    if backend != "ollama":
        return
    ok = start_bundled_ollama()
    if ok and _truthy("OLLAMA_ENSURE_MODEL", "true"):
        ensure_model_async()
