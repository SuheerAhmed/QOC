"""Gemma 4 E2B-IT audio ASR adapter for the QOC pipeline.

Uses google/gemma-4-E2B-it (local folder under models/ preferred).
Stereo QOC calls: left = Agent, right = Customer (same as Whisper).
Gemma audio input is capped at ~30 s — channels are silence-split into ≤28 s clips.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DEFAULT_LOCAL_MODEL = ROOT / "models" / "gemma-4-E2B-it"
HF_MODEL_ID = "google/gemma-4-E2B-it"

ASR_PROMPT = (
    "Transcribe the following speech segment in its original language. "
    "Follow these specific instructions for formatting the answer:\n"
    "* Only output the transcription, with no newlines.\n"
    "* When transcribing numbers, write the digits, i.e. write 1.7 and not one "
    "point seven, and write 3 instead of three."
)

_TURN_TAG_RE = re.compile(r"</?turn\|?>", re.IGNORECASE)


def _env(key: str, default: str) -> str:
    v = os.getenv(key)
    return default if v is None or v.strip() == "" else v.strip()


def _env_int(key: str, default: int) -> int:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return default
    return int(v)


def _env_float(key: str, default: float) -> float:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return default
    return float(v)


def resolve_gemma_model_id() -> str:
    """Local weights folder if present; else Hugging Face id."""
    configured = _env("GEMMA_MODEL", str(DEFAULT_LOCAL_MODEL))
    path = Path(configured)
    if not path.is_absolute():
        path = ROOT / path
    if path.is_dir() and (path / "config.json").exists():
        return str(path)
    if configured.replace("\\", "/").startswith("models/"):
        hf = _env("GEMMA_MODEL_HF", HF_MODEL_ID)
        print(
            f"[gemma] Local weights not found at {path} (need config.json). "
            f"Using Hugging Face id {hf!r}. Download with:\n"
            f"  hf download {HF_MODEL_ID} --local-dir models/gemma-4-E2B-it"
        )
        return hf
    return configured


def _clean_transcript(text: str) -> str:
    text = _TURN_TAG_RE.sub("", text or "")
    text = text.replace("<|turn|>", "").replace("</turn|>", "")
    return " ".join(text.split()).strip()


def _segment_mono(audio: np.ndarray, sr: int, top_db: float, max_seg_s: float) -> list[tuple[int, int]]:
    """Silence-split mono float audio into clips of at most max_seg_s."""
    max_len = int(max_seg_s * sr)
    intervals = librosa.effects.split(audio, top_db=top_db, frame_length=2048, hop_length=512)
    pieces: list[tuple[int, int]] = []
    for s, e in intervals:
        while e - s > max_len:
            pieces.append((s, s + max_len))
            s += max_len
        if e - s > sr * 0.2:
            pieces.append((s, e))
    merged: list[tuple[int, int]] = []
    for s, e in pieces:
        if merged and e - merged[-1][0] <= max_len and s - merged[-1][1] < sr * 1.0:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


class GemmaTranscriber:
    """Gemma 4 E2B-IT multimodal ASR (stereo L/R channels)."""

    def __init__(self, model_id: str | None = None):
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.engine_name = "gemma"
        self.model_id = model_id or resolve_gemma_model_id()
        self.sr = _env_int("SAMPLE_RATE", 16000)
        self.max_seg_s = min(_env_float("GEMMA_MAX_SEG_S", 28.0), 30.0)
        self.top_db = _env_float("GEMMA_TOP_DB", _env_float("TOP_DB", 35.0))
        self.max_new_tokens = _env_int("GEMMA_MAX_NEW_TOKENS", 512)
        self.prompt = _env("GEMMA_ASR_PROMPT", ASR_PROMPT)

        print(f"Gemma 4 E2B-IT ASR ({self.model_id}) loading…")
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            self.model_id,
            dtype="auto",
            device_map="auto",
        ).eval()
        self.device = next(self.model.parameters()).device
        print(f"Gemma 4 E2B-IT ASR ready on {self.device} | max clip {self.max_seg_s:.0f}s")

    def _transcribe_clip(self, clip: np.ndarray) -> str:
        clip = np.asarray(clip, dtype=np.float32).reshape(-1)
        if clip.size < int(0.2 * self.sr):
            return ""
        peak = float(np.max(np.abs(clip))) if clip.size else 0.0
        if peak > 1.0:
            clip = clip / peak

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt},
                    {"type": "audio", "audio": clip},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        inputs = {
            k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()
        }
        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        raw = self.processor.decode(outputs[0][input_len:], skip_special_tokens=True)
        if hasattr(self.processor, "parse_response"):
            try:
                parsed = self.processor.parse_response(raw)
                if isinstance(parsed, dict):
                    raw = parsed.get("content") or parsed.get("text") or raw
                elif isinstance(parsed, str) and parsed.strip():
                    raw = parsed
            except Exception:
                pass
        return _clean_transcript(raw)

    def transcribe_audio(self, audio: np.ndarray, speaker: str) -> list[dict]:
        """Silence-split one mono channel and ASR each ≤30 s clip."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        segs = _segment_mono(audio, self.sr, self.top_db, self.max_seg_s)
        out: list[dict] = []
        for s, e in segs:
            text = self._transcribe_clip(audio[s:e])
            if not text:
                continue
            out.append(
                {
                    "start": round(s / self.sr, 2),
                    "end": round(e / self.sr, 2),
                    "speaker": speaker,
                    "text": text,
                    "avg_logprob": None,
                    "no_speech_prob": None,
                    "compression_ratio": None,
                    "asr_alternatives": [],
                    "asr_low_confidence": False,
                    "engine": "gemma",
                }
            )
        return out
