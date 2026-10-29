"""MOSS-Transcribe-Diarize adapter for the QOC pipeline.

Uses the vendored package under third_party/MOSS-Transcribe-Diarize and weights
from models/MOSS-Transcribe-Diarize (or a Hugging Face id).

Stereo QOC calls: MOSS runs on the **full mix** (diarization), not L/R channels.
S01 → Agent, S02 → Customer by default (override via MOSS_S01 / MOSS_S02).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
THIRD_PARTY = ROOT / "third_party" / "MOSS-Transcribe-Diarize"
DEFAULT_LOCAL_MODEL = ROOT / "models" / "MOSS-Transcribe-Diarize"


def _env(key: str, default: str) -> str:
    v = os.getenv(key)
    return default if v is None or v.strip() == "" else v.strip()


def _env_int(key: str, default: int) -> int:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return default
    return int(v)


def ensure_moss_on_path() -> Path:
    """Prefer editable install; else add vendored source to sys.path."""
    if not THIRD_PARTY.is_dir():
        raise RuntimeError(
            f"Missing {THIRD_PARTY}. Clone with:\n"
            f"  git clone https://github.com/OpenMOSS/MOSS-Transcribe-Diarize.git "
            f"third_party/MOSS-Transcribe-Diarize"
        )
    src = str(THIRD_PARTY)
    if src not in sys.path:
        sys.path.insert(0, src)
    return THIRD_PARTY


def resolve_moss_model_id() -> str:
    """Local folder if weights exist; else HF id."""
    configured = _env("MOSS_MODEL", str(DEFAULT_LOCAL_MODEL))
    path = Path(configured)
    if not path.is_absolute():
        path = ROOT / path
    # Heuristic: config.json present → local checkout of weights
    if path.is_dir() and (path / "config.json").exists():
        return str(path)
    # Relative path that isn't downloaded yet → fall back to HF id with a hint
    if configured.replace("\\", "/").startswith("models/"):
        hf = _env("MOSS_MODEL_HF", "OpenMOSS-Team/MOSS-Transcribe-Diarize")
        print(
            f"[moss] Local weights not found at {path} (need config.json). "
            f"Using Hugging Face id {hf!r}. Download with:\n"
            f"  hf download OpenMOSS-Team/MOSS-Transcribe-Diarize "
            f"--local-dir models/MOSS-Transcribe-Diarize"
        )
        return hf
    return configured


class MossTranscriber:
    """End-to-end MOSS diarize ASR; returns QOC-style segment dicts."""

    def __init__(self, model_id: str | None = None, max_new_tokens: int | None = None):
        ensure_moss_on_path()
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        from moss_transcribe_diarize.inference_utils import (
            build_transcription_messages,
            generate_transcription,
            resolve_device,
        )
        from moss_transcribe_diarize import parse_transcript

        self._torch = torch
        self._build_messages = build_transcription_messages
        self._generate = generate_transcription
        self._parse = parse_transcript

        self.model_id = model_id or resolve_moss_model_id()
        self.max_new_tokens = (
            max_new_tokens
            if max_new_tokens is not None
            else _env_int("MOSS_MAX_NEW_TOKENS", 8192)
        )
        self.s01 = _env("MOSS_S01", _env("SPEAKER_LEFT", "Agent"))
        self.s02 = _env("MOSS_S02", _env("SPEAKER_RIGHT", "Customer"))
        hotwords = _env("MOSS_HOTWORDS", "")
        self.hotwords = [h.strip() for h in hotwords.split(",") if h.strip()]

        self.device = resolve_device(_env("MOSS_DEVICE", "auto"))
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        print(f"MOSS-Transcribe-Diarize ({self.model_id}) on {self.device} / {self.dtype}")

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            dtype="auto",
            attn_implementation=_env("MOSS_ATTN", "sdpa"),
        ).to(dtype=self.dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
        )

    def _map_speaker(self, label: str) -> str:
        raw = (label or "").strip().upper().replace("[", "").replace("]", "")
        if raw in {"S01", "1"}:
            return self.s01
        if raw in {"S02", "2"}:
            return self.s02
        # Extra speakers: keep tagged so LLM can still see them
        if raw.startswith("S") and raw[1:].isdigit():
            return f"Speaker{raw[1:]}"
        return label or "Speaker"

    def transcribe_path(self, audio_path: Path) -> tuple[list[dict], str, float]:
        """Run MOSS on one file. Returns (segments, raw_text, duration_hint_s)."""
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)

        from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT

        prompt = _env("MOSS_PROMPT", "") or DEFAULT_PROMPT
        if self.hotwords:
            prompt = f"{prompt}热词提示：" + ", ".join(self.hotwords)
        messages = self._build_messages(str(audio_path), prompt=prompt)
        result = self._generate(
            self.model,
            self.processor,
            messages,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            device=self.device,
            dtype=self.dtype,
        )
        raw_text = (result.get("text") or "").strip()
        segments: list[dict] = []
        duration = 0.0
        for seg in self._parse(raw_text):
            start = float(getattr(seg, "start", 0.0) or 0.0)
            end = float(getattr(seg, "end", start) or start)
            text = (getattr(seg, "text", "") or "").strip()
            speaker = self._map_speaker(str(getattr(seg, "speaker", "") or ""))
            if not text:
                continue
            duration = max(duration, end)
            segments.append(
                {
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "speaker": speaker,
                    "text": text,
                    "avg_logprob": None,
                    "no_speech_prob": None,
                    "compression_ratio": None,
                    "asr_alternatives": [],
                    "asr_low_confidence": False,
                    "engine": "moss",
                }
            )
        segments.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
        return segments, raw_text, duration
