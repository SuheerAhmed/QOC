"""Encrypt transcripts on disk. Existing plaintext runs still open."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_PATH = ROOT / "config" / "data.key"
PREFIX = "enc1:"


def _fernet():
    try:
        from cryptography.fernet import Fernet
    except ImportError:
        return None
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not KEY_PATH.is_file():
        KEY_PATH.write_bytes(Fernet.generate_key())
    try:
        return Fernet(KEY_PATH.read_bytes().strip())
    except (OSError, ValueError):
        return None


def seal(text: str) -> str:
    if not text or text.startswith(PREFIX):
        return text
    box = _fernet()
    if box is None:
        return text
    return PREFIX + box.encrypt(text.encode("utf-8")).decode("ascii")


def open_text(text: str) -> str:
    if not text or not str(text).startswith(PREFIX):
        return text
    box = _fernet()
    if box is None:
        return text
    try:
        return box.decrypt(str(text)[len(PREFIX) :].encode("ascii")).decode("utf-8")
    except Exception:
        return text


def seal_job(job: dict) -> dict:
    result = job.get("result")
    if not isinstance(result, dict):
        return job
    dialogue = result.get("dialogue")
    if isinstance(dialogue, str) and dialogue and not dialogue.startswith(PREFIX):
        result["dialogue"] = seal(dialogue)
    return job


def open_job(job: dict) -> dict:
    result = job.get("result")
    if isinstance(result, dict) and isinstance(result.get("dialogue"), str):
        result["dialogue"] = open_text(result["dialogue"])
    return job
