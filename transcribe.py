"""Urdu call STT helpers used by the FastAPI UI pipeline.

Production path (UI): upload → Whisper large-v3 (models/whisper-large-v3) →
local Qwen3.8 27B (Ollama) correction + QACE scoring.

Optional CLI (legacy):
  python transcribe.py --transcript --force
  python transcribe.py --llm --force

Stereo Whisper: left = Agent, right = Customer. Settings: ./.env
Outputs: stt_output/ · llm_output/
"""
import argparse
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _env(key: str, default: str) -> str:
    v = os.getenv(key)
    return default if v is None or v.strip() == "" else v.strip()


def _env_bool(key: str, default: bool) -> bool:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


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


import imageio_ffmpeg
import librosa
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

WHISPER_MODEL = _env("WHISPER_MODEL", "models/whisper-large-v3")
WAV2VEC2_MODEL = _env("WAV2VEC2_MODEL", "kingabzpro/wav2vec2-large-xls-r-300m-Urdu")
LLM_ENABLED_DEFAULT = _env_bool("LLM_ENABLED", True)
LLM_BACKEND = _env("LLM_BACKEND", "ollama")  # ollama | openrouter | openai
LLM_MODEL = _env("LLM_MODEL", "qwen3.8:27b-iq4xs")
OLLAMA_HOST = _env("OLLAMA_HOST", "http://127.0.0.1:11434")
SR = _env_int("SAMPLE_RATE", 16000)
MAX_SEG_S = _env_float("MAX_SEG_S", 20.0)  # Whisper hard limit is 30 s
BATCH_SIZE_DEFAULT = _env_int("BATCH_SIZE", 16)
BEAMS_DEFAULT = _env_int("BEAMS", 5)
# Stronger beams on noisy phone (Customer) channel
CUSTOMER_BEAMS = _env_int("CUSTOMER_BEAMS", max(BEAMS_DEFAULT, 8))
WHISPER_RETRY_BEAMS = _env_int("WHISPER_RETRY_BEAMS", 10)
WHISPER_LOW_LOGPROB = _env_float("WHISPER_LOW_LOGPROB", -0.55)
WHISPER_HIGH_NO_SPEECH = _env_float("WHISPER_HIGH_NO_SPEECH", 0.50)
WHISPER_RETRY_ALTERNATIVES = _env_int("WHISPER_RETRY_ALTERNATIVES", 2)
TOP_DB_DEFAULT = _env_float("TOP_DB", 35)
# Short Agent-only glossary. Long English prompts get echoed as Customer "speech".
WHISPER_INITIAL_PROMPT = _env(
    "WHISPER_INITIAL_PROMPT",
    "بی آئی ایس پی، شناختی کارڈ، قسط، ریٹیلر، اکاؤنٹ ناٹ فاؤنڈ، شکایت۔",
)
WHISPER_RETRY_PROMPT = _env(
    "WHISPER_RETRY_PROMPT",
    "پاکستانی کال سینٹر اردو۔ BISP، CNIC، شناختی کارڈ، قسط، ریٹیلر۔",
)
# Silero VAD: split long speech; threshold below 0.5 so quiet phone audio is not dropped
# 10s default keeps CNIC/name dictation in fewer chunks than the old 6s split.
WHISPER_MAX_SPEECH_S = _env_float("WHISPER_MAX_SPEECH_S", 10.0)
WHISPER_MIN_SILENCE_MS = _env_int("WHISPER_MIN_SILENCE_MS", 250)
WHISPER_SPEECH_PAD_MS = _env_int("WHISPER_SPEECH_PAD_MS", 200)
WHISPER_VAD_THRESHOLD = _env_float("WHISPER_VAD_THRESHOLD", 0.35)
# Same-speaker digit runs (CNIC/phone) may pause longer than narrative merges.
DIGIT_MERGE_GAP_S = _env_float("DIGIT_MERGE_GAP_S", 1.75)
# Merge same-speaker ASR segments only across short gaps (and never across the other speaker)
TURN_MERGE_GAP_S = _env_float("TURN_MERGE_GAP_S", 0.45)
# If Whisper assigns a huge end time to little text, clamp duration (words/sec heuristic)
ASR_MIN_WORDS_PER_SEC = _env_float("ASR_MIN_WORDS_PER_SEC", 0.45)
ASR_MAX_SEC_PER_WORD = _env_float("ASR_MAX_SEC_PER_WORD", 0.75)
ASR_DURATION_PAD_S = _env_float("ASR_DURATION_PAD_S", 1.5)
# Above this words/sec, treat as fast talk — never crush timestamps into a crumb
ASR_MAX_WORDS_PER_SEC = _env_float("ASR_MAX_WORDS_PER_SEC", 4.5)
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".amr", ".wma", ".mp4", ".3gp", ".webm"}
SPEAKER_LEFT = _env("SPEAKER_LEFT", "Agent")
SPEAKER_RIGHT = _env("SPEAKER_RIGHT", "Customer")

INPUT_DIR = Path(_env("INPUT_DIR", str(ROOT / "input")))
# Base output root; each ASR engine gets its own subfolder so runs never overwrite.
OUTPUT_ROOT = Path(_env("OUTPUT_DIR", str(ROOT / "output")))
KEYWORDS_FILE = Path(_env("KEYWORDS_FILE", str(ROOT / "keywords.txt")))

# Set by configure_output_dirs(engine) before any stage runs.
OUT_DIR: Path = ROOT / "stt_output"
TXT_DIR: Path = OUT_DIR / "transcripts"
# Dialogue LLM output at project root (separate from STT)
LLM_DIR: Path = Path(_env("OUTPUT_DIR_LLM", str(ROOT / "llm_output")))
LLM_TXT_DIR: Path = LLM_DIR / "transcripts"


def _is_urdu_ct2_whisper(model_id: str | None) -> bool:
    """True for kingabzpro/...-urdu-ct2 ids or a local folder with that name."""
    name = (model_id or "").strip().replace("\\", "/").lower()
    return "urdu-ct2" in name


def configure_output_dirs(engine: str, whisper_model: str | None = None) -> None:
    """Point OUT_DIR / TXT_DIR at STT / engine folders; LLM stays at repo root.

    Whisper stock (large-v3) → stt_output/ at project root (or OUTPUT_DIR_STT / OUTPUT_DIR_WHISPER)
    Whisper Urdu CT2 → output/whisper-urdu-ct2 (or OUTPUT_DIR_WHISPER_URDU)
    wav2vec2 → stt_wav2vec2/ at project root (or OUTPUT_DIR_WAV2VEC2)
    gemma → stt_gemma/ at project root (or OUTPUT_DIR_GEMMA)
    moss → stt_moss/ at project root (or OUTPUT_DIR_MOSS)
    LLM correction → llm_output/ (or OUTPUT_DIR_LLM)
    """
    global OUT_DIR, TXT_DIR, LLM_DIR, LLM_TXT_DIR
    engine = (engine or "whisper").strip().lower()
    label = engine
    if engine == "moss":
        default = ROOT / "stt_moss"
        OUT_DIR = Path(_env("OUTPUT_DIR_MOSS", str(default)))
        label = "moss-transcribe-diarize"
    elif engine == "wav2vec2":
        default = ROOT / "stt_wav2vec2"
        OUT_DIR = Path(_env("OUTPUT_DIR_WAV2VEC2", str(default)))
    elif engine == "gemma":
        default = ROOT / "stt_gemma"
        OUT_DIR = Path(_env("OUTPUT_DIR_GEMMA", str(default)))
        label = "gemma-4-e2b-it"
    elif _is_urdu_ct2_whisper(whisper_model if whisper_model is not None else WHISPER_MODEL):
        default = OUTPUT_ROOT / "whisper-urdu-ct2"
        OUT_DIR = Path(_env("OUTPUT_DIR_WHISPER_URDU", str(default)))
        label = "whisper-urdu-ct2"
    else:
        # Stock Whisper → project-root stt_output/
        default = ROOT / "stt_output"
        OUT_DIR = Path(_env("OUTPUT_DIR_STT", _env("OUTPUT_DIR_WHISPER", str(default))))
        label = "whisper-large-v3"
    TXT_DIR = OUT_DIR / "transcripts"
    LLM_DIR = Path(_env("OUTPUT_DIR_LLM", str(ROOT / "llm_output")))
    LLM_TXT_DIR = LLM_DIR / "transcripts"
    TXT_DIR.mkdir(parents=True, exist_ok=True)
    LLM_TXT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"STT output [{label}]: {OUT_DIR}")
    print(f"LLM output: {LLM_DIR}")

# Optional: pin HF / torch caches (leave unset to use the user default cache)
if os.getenv("HF_HOME"):
    os.environ["HF_HOME"] = os.environ["HF_HOME"]
if os.getenv("TORCH_HOME"):
    os.environ["TORCH_HOME"] = os.environ["TORCH_HOME"]

URDU_STOPWORDS = set(
    "ہے ہیں ہوں ہو تھا تھی تھے کے کی کا کو میں سے نے اور یہ وہ پر بھی تو جو ایک نہیں کہ اس ان "
    "آپ ہم میں جی گا گی گے رہا رہی رہے دیا لیے لئے ہی نا کیا کر کرنا کرتے کرو جب اب یا لیکن "
    "کچھ سب بہت ہوا ہوئی ہوگا تم مجھے ہمیں انہوں اپنے اپنی اپنا والے والی وہاں یہاں".split()
)


def ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_channels(path: Path) -> int:
    """Return channel count from ffmpeg probe output (defaults to 1 on failure)."""
    r = subprocess.run([ffmpeg_exe(), "-i", str(path)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    info = r.stderr or ""
    # e.g. "Audio: mp3, 8000 Hz, stereo, ..." or "..., 2 channels, ..."
    m = re.search(r"Audio:.*?(mono|stereo|(\d+)\s*channels)", info, re.IGNORECASE | re.DOTALL)
    if not m:
        return 1
    if m.group(2):
        return int(m.group(2))
    return 1 if m.group(1).lower() == "mono" else 2


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


def load_audio(path: Path, channels: int) -> np.ndarray:
    """Decode to 16 kHz float32. Returns shape (n,) mono or (n, 2) stereo (L, R)."""
    n_out = 2 if channels >= 2 else 1
    cmd = [ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
           "-f", "f32le", "-ac", str(n_out), "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype=np.float32).copy()
    if n_out == 2:
        return audio.reshape(-1, 2)
    return audio


def segment(audio: np.ndarray, top_db: float) -> list[tuple[int, int]]:
    """Split on silence, then merge neighbouring speech into chunks of at most MAX_SEG_S."""
    max_len = int(MAX_SEG_S * SR)
    intervals = librosa.effects.split(audio, top_db=top_db, frame_length=2048, hop_length=512)
    # hard-split any single speech run longer than the max
    pieces = []
    for s, e in intervals:
        while e - s > max_len:
            pieces.append((s, s + max_len))
            s += max_len
        if e - s > SR * 0.2:  # drop clicks shorter than 200 ms
            pieces.append((s, e))
    merged = []
    for s, e in pieces:
        if merged and e - merged[-1][0] <= max_len and s - merged[-1][1] < SR * 1.0:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def channel_speech_spans(mono: np.ndarray, sr: int = SR) -> list[tuple[float, float]]:
    """Speech intervals on one channel (left=Agent or right=Customer).

    Bounds come from that channel's energy, so a turn cannot cover the silence
    between two utterances. Gaps under 0.4s stay one utterance.
    """
    if mono is None or len(mono) < int(0.2 * sr):
        return []
    hop = max(1, int(0.02 * sr))
    frame = max(hop, int(0.04 * sr))
    n = 1 + max(0, (len(mono) - frame) // hop)
    rms = np.empty(n, dtype=np.float32)
    x = np.asarray(mono, dtype=np.float32)
    for i in range(n):
        sl = x[i * hop : i * hop + frame]
        rms[i] = np.sqrt(np.mean(sl * sl) + 1e-12)
    peak = float(rms.max()) if n else 0.0
    if peak < 0.008:
        return []
    quiet = float(np.percentile(rms, 40))
    thr = max(quiet * 3.0, peak * 0.08, 0.008)
    active = rms >= thr
    gap_frames = int(0.50 * sr / hop)
    min_frames = int(0.22 * sr / hop)
    pad = 0.05
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i + 1
        while j < n and active[j]:
            j += 1
        if runs and i - runs[-1][1] <= gap_frames:
            runs[-1] = (runs[-1][0], j)
        else:
            runs.append((i, j))
        i = j
    dur = len(x) / sr
    spans: list[tuple[float, float]] = []
    for a, b in runs:
        if b - a < min_frames:
            continue
        t0 = max(0.0, (a * hop) / sr - pad)
        t1 = min(dur, (b * hop + frame) / sr + pad)
        if t1 - t0 >= 0.22:
            spans.append((round(t0, 2), round(t1, 2)))
    return spans


def group_paused_spans(
    spans: list[tuple[float, float]],
    max_gap: float = 2.5,
    max_piece: float = 3.0,
) -> list[list[tuple[float, float]]]:
    """Join short bursts on the same channel separated by a brief pause.

    Digit and date dictation is spoken in pieces with about a second of silence
    between them. Decoding each piece alone yields Urdu fragments; one decode of
    the whole run keeps the number together. Long utterances are left as-is.
    """
    groups: list[list[tuple[float, float]]] = []
    for t0, t1 in spans:
        piece = t1 - t0
        if (
            groups
            and t0 - groups[-1][-1][1] <= max_gap
            and piece <= max_piece
            and all((b - a) <= max_piece for a, b in groups[-1])
        ):
            groups[-1].append((t0, t1))
        else:
            groups.append([(t0, t1)])
    return groups


def realign_vad_segments(
    mono: np.ndarray, segments: list[dict], sr: int = SR
) -> list[dict]:
    """Map VAD-decoded segments back onto real speech bursts on this channel.

    faster-whisper can leave a segment start at the previous burst when silence
    was removed. Its text/end remain useful. Monotonically assign real Silero
    chunks to decoded segments; if the reported end has not reached the next
    chunk, assign that next chunk rather than leaving text in prior silence.
    """
    if not segments:
        return []
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(
        threshold=WHISPER_VAD_THRESHOLD,
        min_speech_duration_ms=180,
        max_speech_duration_s=WHISPER_MAX_SPEECH_S,
        min_silence_duration_ms=WHISPER_MIN_SILENCE_MS,
        speech_pad_ms=WHISPER_SPEECH_PAD_MS,
    )
    raw_chunks = get_speech_timestamps(
        np.asarray(mono, dtype=np.float32), options, sampling_rate=sr
    )
    chunks = [
        (float(c["start"]) / sr, float(c["end"]) / sr)
        for c in raw_chunks
        if float(c["end"]) > float(c["start"])
    ]
    if not chunks:
        return segments

    out: list[dict] = []
    ci = 0
    tolerance = 0.45
    for si, seg in enumerate(segments):
        if ci >= len(chunks):
            out.append(seg)
            continue
        # The next decoded start is often the more useful boundary: a numeric
        # utterance may span several paused bursts while its reported end only
        # covers the first one.
        reported_end = float(seg["end"])
        if si + 1 < len(segments):
            reported_end = max(reported_end, float(segments[si + 1]["start"]))
        else:
            reported_end = float("inf")
        last = ci - 1
        while last + 1 < len(chunks) and chunks[last + 1][1] <= reported_end + tolerance:
            last += 1
        if last < ci:
            # Compressed start/end fell in removed silence: next real burst owns it.
            last = ci
        fixed = dict(seg)
        fixed["start"] = round(chunks[ci][0], 2)
        fixed["end"] = round(chunks[last][1], 2)
        fixed["vad_retimed"] = True
        out.append(fixed)
        ci = last + 1
    return out


def transcribe_channel(audio: np.ndarray, speaker: str, asr, top_db: float) -> list[dict]:
    """Segment + ASR one mono channel; return speaker-labeled segment dicts."""
    if hasattr(asr, "transcribe_audio"):
        return asr.transcribe_audio(audio, speaker=speaker)

    # Legacy wav2vec2 path.
    segs = segment(audio, top_db)
    if not segs:
        return []
    texts = asr([audio[s:e] for s, e in segs], speaker=speaker)
    out = []
    for (s, e), t in zip(segs, texts):
        if not t:
            continue
        out.append(
            clamp_asr_timestamps(
                {
                    "start": round(s / SR, 2),
                    "end": round(e / SR, 2),
                    "speaker": speaker,
                    "text": t,
                }
            )
        )
    return out


class WhisperTranscriber:
    def __init__(self, model_id: str, batch_size: int, beam_size: int):
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        # faster-whisper uses CTranslate2 checkpoints. Map the old Transformers id
        # so existing .env files continue to work. Local folders (e.g. models/whisper-large-v3)
        # are resolved against the project root for offline / production deploys.
        model_name = {
            "openai/whisper-large-v3": "large-v3",
            "openai/whisper-large-v3-turbo": "turbo",
        }.get(model_id, model_id)
        local = Path(model_name)
        if not local.is_absolute():
            local = ROOT / local
        if local.is_dir():
            model_name = str(local.resolve())
        self.batch_size = batch_size
        self.beam_size = beam_size
        self.initial_prompt = (WHISPER_INITIAL_PROMPT or "").strip() or None
        self.retry_prompt = (WHISPER_RETRY_PROMPT or "").strip() or None
        # INT8 Urdu CT2 checkpoints (e.g. kingabzpro/...-urdu-ct2) need int8_float16 on GPU.
        default_compute = "float16" if DEVICE == "cuda" else "int8"
        if "int8" in str(model_name) or str(model_name).endswith("-ct2"):
            default_compute = "int8_float16" if DEVICE == "cuda" else "int8"
        compute_type = _env("WHISPER_COMPUTE_TYPE", default_compute)
        self.model = WhisperModel(
            model_name,
            device=DEVICE,
            compute_type=compute_type,
        )
        self.batched = BatchedInferencePipeline(model=self.model)
        print(
            f"faster-whisper ({model_name}) on {DEVICE}/{compute_type} | beams: {beam_size} "
            f"(customer: {CUSTOMER_BEAMS}, retry: {WHISPER_RETRY_BEAMS})"
        )

    @staticmethod
    def _segment_dict(seg, speaker: str) -> dict:
        item = {
            "start": round(float(seg.start), 2),
            "end": round(float(seg.end), 2),
            "speaker": speaker,
            "text": scrub_asr_text(seg.text.strip()),
            "avg_logprob": round(float(seg.avg_logprob), 4),
            "no_speech_prob": round(float(seg.no_speech_prob), 4),
            "compression_ratio": round(float(seg.compression_ratio), 4),
            "asr_alternatives": [],
            "asr_low_confidence": False,
        }
        return clamp_asr_timestamps(item)

    @staticmethod
    def _is_low_confidence(seg: dict) -> bool:
        # Segment-level scores only — word timestamps roughly double decode cost.
        return (
            float(seg.get("avg_logprob", 0)) < WHISPER_LOW_LOGPROB
            or float(seg.get("no_speech_prob", 0)) > WHISPER_HIGH_NO_SPEECH
            or float(seg.get("compression_ratio", 0)) > 2.4
        )

    def _decode_retry(
        self, chunk: np.ndarray, temperature: float, use_domain_prompt: bool
    ) -> str:
        segments, _ = self.model.transcribe(
            chunk,
            language="ur",
            task="transcribe",
            beam_size=WHISPER_RETRY_BEAMS,
            best_of=5,
            patience=1.2,
            temperature=temperature,
            condition_on_previous_text=False,
            initial_prompt=self.retry_prompt if use_domain_prompt else None,
            word_timestamps=False,
            vad_filter=False,
            no_repeat_ngram_size=4,
        )
        return " ".join(s.text.strip() for s in segments if s.text.strip()).strip()

    def _add_customer_alternatives(
        self, audio: np.ndarray, segments: list[dict]
    ) -> None:
        for seg in segments:
            if not self._is_low_confidence(seg):
                continue
            seg["asr_low_confidence"] = True
            pad = int(0.35 * SR)
            start = max(0, int(float(seg["start"]) * SR) - pad)
            end = min(len(audio), int(float(seg["end"]) * SR) + pad)
            chunk = audio[start:end]
            attempts = [
                (0.0, True),
                (0.35, False),
            ][:max(0, WHISPER_RETRY_ALTERNATIVES)]
            alternatives: list[str] = []
            for temperature, use_prompt in attempts:
                text = self._decode_retry(chunk, temperature, use_prompt)
                if text and text != seg["text"] and text not in alternatives:
                    alternatives.append(text)
            seg["asr_alternatives"] = alternatives

    def _decode_span(self, chunk: np.ndarray, speaker: str) -> dict | None:
        """Decode one channel burst. Timestamps are the burst, not Whisper's window."""
        is_customer = speaker == SPEAKER_RIGHT
        prompt = None if is_customer else self.initial_prompt
        segments, _ = self.model.transcribe(
            np.asarray(chunk, dtype=np.float32),
            language="ur",
            task="transcribe",
            beam_size=CUSTOMER_BEAMS if is_customer else self.beam_size,
            patience=1.0,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            word_timestamps=False,
            vad_filter=False,
            no_repeat_ngram_size=4,
        )
        parts: list[str] = []
        logprobs: list[float] = []
        no_speech: list[float] = []
        compression: list[float] = []
        for seg in segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            parts.append(text)
            logprobs.append(float(seg.avg_logprob))
            no_speech.append(float(seg.no_speech_prob))
            compression.append(float(seg.compression_ratio))
        if not parts:
            return None
        return {
            "text": scrub_asr_text(" ".join(parts)),
            "avg_logprob": round(sum(logprobs) / len(logprobs), 4),
            "no_speech_prob": round(max(no_speech), 4),
            "compression_ratio": round(max(compression), 4),
        }

    def _decode_channel(
        self,
        audio: np.ndarray,
        speaker: str,
        *,
        max_speech_s: float,
        time_offset: float = 0.0,
        word_timestamps: bool = False,
    ) -> list[dict]:
        """Run Whisper+VAD on a mono buffer; shift timestamps by time_offset."""
        is_customer = speaker == SPEAKER_RIGHT
        prompt = None if is_customer else self.initial_prompt
        segments_iter, _ = self.model.transcribe(
            audio,
            language="ur",
            task="transcribe",
            beam_size=CUSTOMER_BEAMS if is_customer else self.beam_size,
            patience=1.1,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            word_timestamps=word_timestamps,
            without_timestamps=False,
            vad_filter=True,
            vad_parameters={
                "threshold": WHISPER_VAD_THRESHOLD,
                "min_silence_duration_ms": WHISPER_MIN_SILENCE_MS,
                "speech_pad_ms": WHISPER_SPEECH_PAD_MS,
                "min_speech_duration_ms": 180,
                "max_speech_duration_s": max_speech_s,
            },
            no_repeat_ngram_size=4,
        )
        out: list[dict] = []
        for seg in segments_iter:
            if not (seg.text or "").strip():
                continue
            item = self._segment_dict(seg, speaker)
            if is_junk_segment(item, prompt=self.initial_prompt):
                continue
            words = []
            for word in getattr(seg, "words", None) or []:
                token = (getattr(word, "word", "") or "").strip()
                if not token:
                    continue
                words.append(
                    {
                        "start": round(float(word.start) + time_offset, 2),
                        "end": round(float(word.end) + time_offset, 2),
                        "text": token,
                    }
                )
            if words:
                item["words"] = words
            if time_offset:
                item["start"] = round(float(item["start"]) + time_offset, 2)
                item["end"] = round(float(item["end"]) + time_offset, 2)
            out.append(item)
        return out

    def _resplit_overlong_segments(
        self, audio: np.ndarray, segments: list[dict], speaker: str
    ) -> list[dict]:
        """Re-decode spans that somehow exceeded max_speech (garbled openings).

        faster-whisper occasionally emits one 20–40s segment with mashed text
        (greeting + later questions). Re-running that window with a tighter
        VAD ceiling yields shorter, cleaner pieces without bank-specific rules.
        """
        limit = float(WHISPER_MAX_SPEECH_S) * 1.05
        tight = min(6.0, max(4.0, float(WHISPER_MAX_SPEECH_S) * 0.6))
        if tight >= float(WHISPER_MAX_SPEECH_S):
            return segments
        out: list[dict] = []
        resplit = 0
        for seg in segments:
            dur = float(seg["end"]) - float(seg["start"])
            if dur <= limit:
                out.append(seg)
                continue
            pad = int(0.08 * SR)
            i0 = max(0, int(float(seg["start"]) * SR) - pad)
            i1 = min(len(audio), int(float(seg["end"]) * SR) + pad)
            if i1 - i0 < int(0.4 * SR):
                out.append(seg)
                continue
            offset = i0 / float(SR)
            local = audio[i0:i1]
            pieces = self._decode_channel(
                local, speaker, max_speech_s=tight, time_offset=offset
            )

            def _in_window(p: dict) -> bool:
                return (
                    float(p["end"]) > float(seg["start"]) - 0.2
                    and float(p["start"]) < float(seg["end"]) + 0.2
                    and bool((p.get("text") or "").strip())
                )

            usable = [p for p in pieces if _in_window(p)]

            # If VAD still returns one mashed blob, chop by channel energy then
            # by fixed windows so openings cannot stay as a 30s wall of text.
            if len(usable) < 2:
                forced: list[dict] = []
                spans = channel_speech_spans(local, SR)
                if len(spans) < 2:
                    # Continuous bleed / weak VAD: forced equal windows
                    t = 0.0
                    local_dur = len(local) / float(SR)
                    while t < local_dur - 0.25:
                        spans.append((t, min(t + tight, local_dur)))
                        t += tight
                for t0, t1 in spans:
                    if t1 - t0 < 0.25:
                        continue
                    s0 = max(0, int(t0 * SR))
                    s1 = min(len(local), int(t1 * SR))
                    if s1 - s0 < int(0.25 * SR):
                        continue
                    forced.extend(
                        self._decode_channel(
                            local[s0:s1],
                            speaker,
                            max_speech_s=min(tight, max(3.0, t1 - t0 + 0.5)),
                            time_offset=offset + t0,
                        )
                    )
                usable = [p for p in forced if _in_window(p)]

            if len(usable) >= 2:
                for p in usable:
                    p["resplit"] = True
                out.extend(usable)
                resplit += 1
                tqdm.write(
                    f"[resplit] {speaker}: {dur:.1f}s blob → {len(usable)} piece(s) "
                    f"(tight max_speech={tight:.1f}s)"
                )
            else:
                out.append(seg)
        if resplit:
            out.sort(key=lambda s: (float(s["start"]), float(s["end"])))
        return out

    def _recover_skipped_spans(
        self, audio: np.ndarray, segments: list[dict], speaker: str
    ) -> list[dict]:
        """Decode channel-energy bursts that Whisper's own VAD left out.

        On these stereo calls the customer channel is quieter. Energy still
        shows the turns, but the default VAD kept only a couple of them and the
        rest were missing from the transcript.
        """
        missed: list[tuple[float, float]] = []
        for start, end in channel_speech_spans(audio, SR):
            dur = end - start
            if dur < 0.35:
                continue
            covered = 0.0
            for seg in segments:
                overlap = min(end, float(seg["end"])) - max(start, float(seg["start"]))
                if overlap > 0:
                    covered += overlap
            if covered < dur * 0.5:
                missed.append((start, end))
        if not missed:
            return segments
        extra: list[dict] = []
        for start, end in missed:
            i0 = max(0, int(start * SR))
            i1 = min(len(audio), int(end * SR))
            if i1 - i0 < int(0.3 * SR):
                continue
            extra.extend(
                self._decode_channel(
                    audio[i0:i1],
                    speaker,
                    max_speech_s=max(3.0, end - start + 0.5),
                    time_offset=start,
                )
            )
        if not extra:
            return segments
        tqdm.write(f"[stt] {speaker}: recovered {len(extra)} turn(s) the first pass skipped")
        merged = segments + extra
        merged.sort(key=lambda s: (float(s["start"]), float(s["end"])))
        return merged

    def transcribe_audio(self, audio: np.ndarray, speaker: str) -> list[dict]:
        """Decode one complete channel with native original-timeline timestamps.

        Left is Agent and right is Customer. Do not use BatchedInferencePipeline
        here: it reduced text quality. WhisperModel restores VAD timestamps to
        the original timeline internally; do not apply a second remapping.
        """
        audio = np.asarray(audio, dtype=np.float32)
        is_customer = speaker == SPEAKER_RIGHT
        segments = self._decode_channel(
            audio, speaker, max_speech_s=float(WHISPER_MAX_SPEECH_S)
        )
        segments = self._recover_skipped_spans(audio, segments, speaker)
        before = len(segments)
        segments = self._resplit_overlong_segments(audio, segments, speaker)
        if is_customer and WHISPER_RETRY_ALTERNATIVES > 0:
            self._add_customer_alternatives(audio, segments)
        tqdm.write(
            f"[stt] {speaker}: {len(segments)} original-timeline segment(s)"
            + (f" (after resplit from {before})" if len(segments) != before else "")
        )
        return segments


class Wav2Vec2Transcriber:
    def __init__(self, use_lm: bool, beam_width: int):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.beam_width = beam_width
        self.lm_processor = None
        if use_lm:
            try:
                from transformers import Wav2Vec2ProcessorWithLM
                self.lm_processor = Wav2Vec2ProcessorWithLM.from_pretrained(WAV2VEC2_MODEL)
            except Exception as exc:  # kenlm missing or LM files unavailable
                print(f"[warn] KenLM decoding unavailable ({exc.__class__.__name__}: {exc}); using greedy decoding")
        self.processor = Wav2Vec2Processor.from_pretrained(WAV2VEC2_MODEL)
        self.model = Wav2Vec2ForCTC.from_pretrained(WAV2VEC2_MODEL, torch_dtype=DTYPE).to(DEVICE).eval()
        print(f"wav2vec2 on {DEVICE} | decoding: {'5-gram KenLM' if self.lm_processor else 'greedy'}")

    @torch.inference_mode()
    def __call__(self, chunks: list[np.ndarray], speaker: str | None = None) -> list[str]:
        texts = []
        for chunk in chunks:
            inputs = self.processor(chunk, sampling_rate=SR, return_tensors="pt")
            logits = self.model(inputs.input_values.to(DEVICE, DTYPE)).logits[0].float()
            if self.lm_processor:
                texts.append(self.lm_processor.decode(logits.cpu().numpy(), beam_width=self.beam_width).text.strip())
            else:
                texts.append(self.processor.decode(torch.argmax(logits, dim=-1)).strip())
        return texts


def analyse(text: str, duration: float, speech: float, keywords: list[str]) -> dict:
    words = re.findall(r"[\w؀-ۿ]+", text)
    content = [w for w in words if w not in URDU_STOPWORDS and len(w) > 1]
    stats = {
        "duration_sec": round(duration, 1),
        "speech_sec": round(speech, 1),
        "silence_pct": round(100 * (1 - speech / duration), 1) if duration else 0,
        "word_count": len(words),
        "words_per_min": round(len(words) / (speech / 60), 1) if speech else 0,
        "top_words": ", ".join(f"{w}({c})" for w, c in Counter(content).most_common(10)),
    }
    for kw in keywords:
        stats[f"kw:{kw}"] = text.count(kw)
    return stats


# Whisper often invents these on silence / channel bleed (phone Urdu calls)
_HALLUCINATION_RE = re.compile(
    r"(صلی\s*اللہ|رضی\s*اللہ|علیہ\s*(وآلہ\s*)?وسلم|خواب\s*صورت\s*الرسول|"
    r"موسیقی|موسیقا|^آمین$|^سبحان\s*اللہ$)",
    re.UNICODE,
)
# Stock English lines Whisper pastes when confused (not spoken Urdu call speech)
_ENGLISH_POLICY_RE = re.compile(
    r"(this means the account|customer should be routed|all discretion of|"
    r"installment account not found retailer|thank you for watching)",
    re.IGNORECASE,
)


def _word_count(text: str) -> int:
    return len(re.findall(r"[\w؀-ۿ]+", text))


def _token_set(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[\w؀-ۿ]+", text) if len(w) > 1}


def is_prompt_echo(text: str, prompt: str | None, min_overlap: float = 0.55) -> bool:
    """True when ASR text is mostly a copy of the Whisper initial_prompt."""
    if not prompt or not text:
        return False
    if _ENGLISH_POLICY_RE.search(text):
        return True
    a, b = _token_set(text), _token_set(prompt)
    if not a or not b:
        return False
    overlap = len(a & b) / max(1, len(a))
    # Short segments that are almost entirely glossary tokens
    return overlap >= min_overlap and len(a) <= max(12, int(1.4 * len(b)))


def is_mostly_english_prose(text: str) -> bool:
    """Drop long Latin-only hallucinations on an Urdu call."""
    letters = re.findall(r"[A-Za-z؀-ۿ]", text)
    if len(letters) < 40:
        return False
    latin = sum(1 for c in letters if "A" <= c <= "z")
    return (latin / len(letters)) >= 0.75


def _clause_similar(a: str, b: str, min_ratio: float = 0.72) -> bool:
    """True when two clauses are near-duplicates (e.g. شناختی کارڈ vs شنانکتی کاڑ)."""
    from difflib import SequenceMatcher

    a, b = (a or "").strip(), (b or "").strip()
    if not a or not b:
        return False
    if a == b:
        return True
    # Token overlap
    ta, tb = _token_set(a), _token_set(b)
    if ta and tb:
        overlap = len(ta & tb) / max(len(ta | tb), 1)
        if overlap >= 0.55 and min(len(ta), len(tb)) >= 2:
            return True
    # Fuzzy string match for Whisper garble of the same phrase
    return SequenceMatcher(None, a, b).ratio() >= min_ratio


def _clause_quality(text: str) -> float:
    """Higher = clearer (glossary hits, fewer odd short garble tokens)."""
    glossary = _token_set(WHISPER_INITIAL_PROMPT or "")
    toks = _token_set(text)
    score = 0.0
    if glossary:
        score += 3.0 * len(toks & glossary)
    # Prefer canonical spellings over Whisper garble
    if "شناختی" in toks:
        score += 2.0
    if "کارڈ" in toks or "کارد" in toks:
        score += 1.0
    if "شنانکتی" in toks or "کاڑ" in toks:
        score -= 2.0
    score += 0.02 * len(text)
    return score


def _collapse_near_duplicate_clauses(text: str) -> str:
    """Drop repeated asks like 'شناختی کارڈ…، شنانکتی کاڑ…'."""
    parts = re.split(r"[،,]\s*", text)
    kept: list[str] = []
    for part in parts:
        p = part.strip(" .۔")
        if not p:
            continue
        if kept and _clause_similar(kept[-1], p):
            # Keep the clearer clause (glossary / canonical spelling), not just longer
            if _clause_quality(p) > _clause_quality(kept[-1]):
                kept[-1] = p
            continue
        kept.append(p)
    return "، ".join(kept)


def scrub_asr_text(text: str) -> str:
    """Rule-based ASR cleanup (no LLM): strip hallucinations / English paste / repeats.

    This is cheap post-STT text hygiene — not meaning repair. It:
      - drops English policy / YouTube-style pasted sentences
      - drops long Latin-only prose on Urdu calls
      - strips known religious/music hallucination scraps when they dominate a clause
      - collapses near-duplicate consecutive clauses (garbled repeats)
    """
    text = (text or "").strip()
    if not text:
        return ""
    # Split on Latin sentence ends or Urdu danda; keep non-hallucinated chunks.
    parts = re.split(r"(?<=[.!?۔])\s+|\n+", text)
    kept: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if _ENGLISH_POLICY_RE.search(p):
            continue
        if is_mostly_english_prose(p):
            continue
        # Whole-clause hallucination scraps
        if _HALLUCINATION_RE.search(p) and _word_count(p) <= 8:
            continue
        kept.append(p)
    text = " ".join(kept).strip()
    if not text:
        return ""
    text = _collapse_near_duplicate_clauses(text)
    # Tidy leftover punctuation / spaces
    text = re.sub(r"[،,]\s*[،,]+", "،", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(" ،,")


_OPENING_GOODBYE_RE = re.compile(
    r"^(?:شکریہ[،,]?\s*)?(?:اللہ|خدا)\s*حافظ[.۔!؟?\s]*$",
)


def is_opening_goodbye_hallucination(seg: dict) -> bool:
    """Drop a goodbye heard on the opening music, not the real close at the end.

    Whisper writes اللہ حافظ over the first seconds when the other hearing is
    music or the segment is mostly non-speech. A goodbye later in the call stays.
    """
    try:
        start = float(seg.get("start", 9999))
    except (TypeError, ValueError):
        return False
    if start > 15:
        return False
    text = re.sub(r"\s+", " ", (seg.get("text") or "").strip())
    if not _OPENING_GOODBYE_RE.match(text):
        return False
    if float(seg.get("no_speech_prob") or 0) > WHISPER_HIGH_NO_SPEECH:
        return True
    alts = " ".join(str(alt) for alt in (seg.get("asr_alternatives") or []))
    return bool(_HALLUCINATION_RE.search(alts))


def is_junk_segment(seg: dict, prompt: str | None = None) -> bool:
    """Drop micro-bleed spurts and common Whisper hallucination scraps."""
    text = (seg.get("text") or "").strip()
    if not text:
        return True
    if is_opening_goodbye_hallucination(seg):
        return True
    dur = float(seg["end"]) - float(seg["start"])
    n = _word_count(text)
    if dur < 0.25:
        return True
    if dur < 0.45 and n <= 2:
        return True
    if _HALLUCINATION_RE.search(text) and n <= 10:
        return True
    if is_prompt_echo(text, prompt):
        return True
    if is_mostly_english_prose(text):
        return True
    if _ENGLISH_POLICY_RE.search(text) and n >= 8:
        return True
    return False


def clamp_asr_timestamps(seg: dict) -> dict:
    """Shrink only sparse hallucinations: little text stretched over a long window.

    Do not cap every segment at the VAD split length. A long Agent utterance
    must keep the timestamps Whisper assigned, or later turns overlap it.
    Never invent a later end.
    """
    if seg.get("channel_bounded"):
        return seg
    text = (seg.get("text") or "").strip()
    start = float(seg["start"])
    end = float(seg["end"])
    dur = end - start
    if dur <= 0.05:
        return seg
    words = max(_word_count(text), 1)
    wps = words / dur
    # Only the "few words, many seconds" case. Dense speech keeps model times.
    if wps >= ASR_MIN_WORDS_PER_SEC:
        return seg
    max_dur = max(2.0, words * ASR_MAX_SEC_PER_WORD + ASR_DURATION_PAD_S)
    if dur <= max_dur:
        return seg
    seg = dict(seg)
    seg["end"] = round(start + max_dur, 2)
    seg["timestamp_clamped"] = True
    return seg


def drop_crosstalk(segments: list[dict]) -> list[dict]:
    """Drop short spurts that sit inside a longer turn from the other speaker (stereo bleed)."""
    kept = []
    for s in segments:
        dur = float(s["end"]) - float(s["start"])
        if dur >= 1.2:
            kept.append(s)
            continue
        bleed = False
        for o in segments:
            if o["speaker"] == s["speaker"]:
                continue
            odur = float(o["end"]) - float(o["start"])
            if odur < 2.0:
                continue
            overlap = max(0.0, min(float(s["end"]), float(o["end"])) - max(float(s["start"]), float(o["start"])))
            if dur > 0 and overlap / dur >= 0.7:
                bleed = True
                break
        if not bleed:
            kept.append(s)
    return kept


def _other_speaker_in_span(
    segments: list[dict], speaker: str, t0: float, t1: float, min_overlap: float = 0.15
) -> bool:
    """True if a different speaker has speech overlapping (t0, t1)."""
    if t1 <= t0:
        return False
    for s in segments:
        if s["speaker"] == speaker:
            continue
        lo = max(float(s["start"]), t0)
        hi = min(float(s["end"]), t1)
        if hi - lo >= min_overlap:
            return True
    return False


# ASCII / Arabic-Indic digits + common spoken English digit names Whisper emits in Urdu calls
_DIGIT_CHAR_RE = re.compile(r"[0-9٠-٩۰-۹]")
_SPOKEN_DIGIT_RE = re.compile(
    r"(?:صفر|ایک|دو|تین|چار|پانچ|چھ|سات|آٹھ|نو|دس|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"ون|ٹو| تھری|فور|فائیو|سکس|سیون|ایٹ|نائن|ٹین|"
    r"ڈبل|ڈبلو|ڈبل یو)",
    re.IGNORECASE,
)


def _utterance_kind(text: str) -> str:
    """Coarse content class so CNIC/name dictation is not glued into narrative."""
    text = (text or "").strip()
    if not text:
        return "empty"
    words = _word_count(text)
    digit_chars = len(_DIGIT_CHAR_RE.findall(text))
    spoken = len(_SPOKEN_DIGIT_RE.findall(text))
    # Pure / mostly numeric (e.g. 520198, 536, or 3-5-2-0-1)
    compact = re.sub(r"[\s\-–—./]", "", text)
    if compact and digit_chars == len(compact) and digit_chars >= 3:
        return "digit"
    if digit_chars >= 4 and digit_chars >= max(3, int(0.4 * max(len(compact), 1))):
        return "digit"
    if spoken >= 2 and words <= 12:
        return "digit"
    if words <= 3 and digit_chars == 0:
        return "short"
    return "narr"


def merge_turns(segments: list[dict], max_gap: float | None = None) -> list[dict]:
    """Merge consecutive same-speaker segments into dialogue turns.

    Never merge across another speaker's activity, and never glue CNIC/digit
    dictation or tiny replies into a long narrative turn.
    """
    gap = TURN_MERGE_GAP_S if max_gap is None else max_gap
    turns: list[dict] = []
    for s in segments:
        text = (s.get("text") or "").strip()
        kind = _utterance_kind(text)
        evidence = {
            "start": float(s["start"]),
            "end": float(s["end"]),
            "primary": text,
            "alternatives": list(s.get("asr_alternatives") or []),
            "avg_logprob": s.get("avg_logprob"),
            "no_speech_prob": s.get("no_speech_prob"),
            "low_confidence": bool(s.get("asr_low_confidence", False)),
            "kind": kind,
        }
        prev_kind = _utterance_kind(turns[-1]["text"]) if turns else None
        kinds_ok = prev_kind is None or (
            kind == prev_kind and kind == "narr"
        ) or (kind == prev_kind == "digit")
        # Allow short+short merge (جی جی); never narr+digit or digit+narr
        if prev_kind == "short" and kind == "short":
            kinds_ok = True
        # Digit dictation often has longer pauses between chunks
        allowed_gap = DIGIT_MERGE_GAP_S if (kind == "digit" and prev_kind == "digit") else gap
        can_merge = (
            turns
            and turns[-1]["speaker"] == s["speaker"]
            and float(s["start"]) - float(turns[-1]["end"]) <= allowed_gap
            and kinds_ok
            and not _other_speaker_in_span(
                segments, s["speaker"], float(turns[-1]["end"]), float(s["start"])
            )
            and not _other_speaker_in_span(
                segments, s["speaker"], float(turns[-1]["start"]), float(s["end"])
            )
        )
        if can_merge:
            turns[-1]["end"] = max(float(turns[-1]["end"]), float(s["end"]))
            turns[-1]["text"] = f"{turns[-1]['text']} {text}".strip()
            turns[-1]["asr_evidence"].append(evidence)
            turns[-1]["asr_low_confidence"] = (
                turns[-1]["asr_low_confidence"] or evidence["low_confidence"]
            )
        else:
            turns.append(
                {
                    "start": float(s["start"]),
                    "end": float(s["end"]),
                    "speaker": s["speaker"],
                    "text": text,
                    "asr_evidence": [evidence],
                    "asr_low_confidence": evidence["low_confidence"],
                }
            )
    for t in turns:
        t["start"] = round(t["start"], 2)
        t["end"] = round(t["end"], 2)
    return turns


def reconstruct_dialogue(turns: list[dict]) -> list[dict]:
    """Clip turns that falsely span across the other speaker into interleaved A/B.

    Only clip *sparse* timestamp lies (little text over a long window). Fast
    overlapping talk (high words/sec) must keep its span — cutting it used to
    dump a full Agent answer into a ~1s crumb and look like skipped speech.
    """
    if len(turns) < 2:
        return turns

    src = sorted(
        (dict(t) for t in turns if (t.get("text") or "").strip()),
        key=lambda t: (float(t["start"]), float(t["end"]), t["speaker"]),
    )
    clipped: list[dict] = []
    for t in src:
        start = float(t["start"])
        end = float(t["end"])
        text = (t.get("text") or "").strip()
        dur = end - start
        if dur < 0.25:
            continue
        words = _word_count(text)
        wps = words / max(dur, 0.1)
        # Dense / fast speech: keep timestamps even if the other channel overlaps
        if wps >= ASR_MAX_WORDS_PER_SEC * 0.75 and words >= 6:
            nt = dict(t)
            nt["start"] = round(start, 2)
            nt["end"] = round(end, 2)
            clipped.append(nt)
            continue
        cut = end
        sparse = wps < ASR_MIN_WORDS_PER_SEC * 1.5
        for o in src:
            if o["speaker"] == t["speaker"]:
                continue
            o_start = float(o["start"])
            # Other speaker begins during our turn → candidate cut point
            if not (start + 0.35 < o_start < end - 0.25):
                continue
            # Only cut sparse "timestamp lie" turns — never crush fast dual-talk
            if sparse:
                cut = min(cut, o_start)
        # If clipping would create an impossibly dense crumb, keep original end
        if cut < end - 0.05:
            cut_wps = words / max(cut - start, 0.05)
            if cut - start < 0.5 or cut_wps > ASR_MAX_WORDS_PER_SEC:
                cut = end
        if cut - start < 0.3:
            # Never drop real text — keep original span instead of deleting the turn
            cut = end
        nt = dict(t)
        nt["start"] = round(start, 2)
        nt["end"] = round(cut, 2)
        if cut < end - 0.05:
            nt["reconstructed"] = True
        clipped.append(nt)

    clipped.sort(key=lambda t: (float(t["start"]), float(t["end"]), t["speaker"]))

    # Re-merge adjacent same-speaker crumbs only when nobody else is between
    # and content kinds match (don't re-glue digits into narrative).
    merged: list[dict] = []
    for t in clipped:
        kind = _utterance_kind(t["text"])
        prev_kind = _utterance_kind(merged[-1]["text"]) if merged else None
        can = (
            merged
            and merged[-1]["speaker"] == t["speaker"]
            and float(t["start"]) - float(merged[-1]["end"]) <= TURN_MERGE_GAP_S
            and kind == prev_kind
            and kind in {"narr", "digit", "short"}
            and not any(
                o["speaker"] != t["speaker"]
                and float(o["end"]) > float(merged[-1]["end"])
                and float(o["start"]) < float(t["start"])
                for o in clipped
            )
        )
        # Never re-glue across another speaker overlapping either piece (stereo).
        if can and _other_speaker_in_span(
            clipped, t["speaker"], float(merged[-1]["start"]), float(t["end"])
        ):
            can = False
        if can:
            merged[-1]["end"] = max(float(merged[-1]["end"]), float(t["end"]))
            merged[-1]["text"] = f"{merged[-1]['text']} {t['text']}".strip()
            merged[-1]["asr_evidence"] = list(merged[-1].get("asr_evidence") or []) + list(
                t.get("asr_evidence") or []
            )
            continue
        merged.append(t)
    for t in merged:
        t["start"] = round(float(t["start"]), 2)
        t["end"] = round(float(t["end"]), 2)
    return merged


def split_dictation_turns(turns: list[dict]) -> list[dict]:
    """Pull CNIC/phone digit chunks (and short replies) out of narrative blobs."""
    out: list[dict] = []
    for t in turns:
        ev = list(t.get("asr_evidence") or [])
        if len(ev) <= 1:
            out.append(t)
            continue

        groups: list[dict] = []
        for e in ev:
            primary = (e.get("primary") or "").strip()
            kind = e.get("kind") or _utterance_kind(primary)
            if kind == "empty":
                continue
            if groups and groups[-1]["kind"] == kind and kind in {"narr", "digit", "short"}:
                groups[-1]["ev"].append(e)
            else:
                groups.append({"kind": kind, "ev": [e]})

        if len(groups) <= 1:
            out.append(t)
            continue

        for g in groups:
            text = " ".join((e.get("primary") or "").strip() for e in g["ev"]).strip()
            if not text:
                continue
            out.append(
                {
                    "start": round(float(g["ev"][0]["start"]), 2),
                    "end": round(float(g["ev"][-1]["end"]), 2),
                    "speaker": t["speaker"],
                    "text": text,
                    "asr_evidence": g["ev"],
                    "asr_low_confidence": any(e.get("low_confidence") for e in g["ev"]),
                    "dictation_split": g["kind"] == "digit",
                }
            )
    out.sort(key=lambda x: (float(x["start"]), float(x["end"]), x["speaker"]))
    return out


def coalesce_digit_spans(turns: list[dict]) -> list[dict]:
    """Merge consecutive same-speaker digit turns after reconstruction/split.

    Whisper often emits CNIC/phone as many short clips; a wider gap keeps them
    as one field for the LLM digit-recovery pass.
    """
    if len(turns) < 2:
        return turns
    out: list[dict] = []
    for t in turns:
        kind = _utterance_kind(t.get("text") or "")
        if (
            out
            and out[-1]["speaker"] == t["speaker"]
            and _utterance_kind(out[-1].get("text") or "") == "digit"
            and kind == "digit"
            and float(t["start"]) - float(out[-1]["end"]) <= DIGIT_MERGE_GAP_S
            and not _other_speaker_in_span(
                turns, t["speaker"], float(out[-1]["end"]), float(t["start"]), min_overlap=0.12
            )
        ):
            out[-1]["end"] = max(float(out[-1]["end"]), float(t["end"]))
            out[-1]["text"] = f"{out[-1]['text']} {t['text']}".strip()
            out[-1]["asr_evidence"] = list(out[-1].get("asr_evidence") or []) + list(
                t.get("asr_evidence") or []
            )
            out[-1]["asr_low_confidence"] = bool(out[-1].get("asr_low_confidence")) or bool(
                t.get("asr_low_confidence")
            )
            out[-1]["digit_coalesced"] = True
            continue
        nt = dict(t)
        nt["start"] = round(float(nt["start"]), 2)
        nt["end"] = round(float(nt["end"]), 2)
        out.append(nt)
    for t in out:
        t["start"] = round(float(t["start"]), 2)
        t["end"] = round(float(t["end"]), 2)
    return out


def clean_segments(
    raw: list[dict], prompt: str | None = None
) -> tuple[list[dict], list[dict]]:
    """Filter junk/bleed/prompt-echo, scrub text, clamp timestamps, merge, reconstruct."""
    prompt = prompt if prompt is not None else (WHISPER_INITIAL_PROMPT or "").strip() or None
    kept: list[dict] = []
    for s in raw:
        s = dict(s)
        s["text"] = scrub_asr_text(s.get("text") or "")
        if is_junk_segment(s, prompt=prompt):
            continue
        kept.append(clamp_asr_timestamps(s))
    kept = drop_crosstalk(kept)
    kept.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
    turns = merge_turns(kept)
    turns = reconstruct_dialogue(turns)
    turns = split_dictation_turns(turns)
    turns = coalesce_digit_spans(turns)
    # Final scrub on turn text (evidence may have been joined)
    for t in turns:
        t["text"] = scrub_asr_text(t.get("text") or "")
    turns = [t for t in turns if (t.get("text") or "").strip()]
    turns.sort(key=lambda t: (float(t["start"]), float(t["end"]), t["speaker"]))
    return kept, turns


def format_dialogue(turns: list[dict]) -> str:
    """Human-readable Agent/Customer blocks with blank lines between turns."""
    blocks = []
    for t in turns:
        blocks.append(f"{t['speaker']} [{fmt(t['start'])} – {fmt(t['end'])}]\n{t['text']}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_transcript_files(stem: Path, result: dict) -> None:
    stem.with_suffix(".txt").write_text(format_dialogue(result.get("turns") or result["segments"]), encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def scrub_segments(raw: list[dict]) -> list[dict]:
    """Apply scrub_asr_text to every segment (and digit alternatives lightly)."""
    out: list[dict] = []
    for s in raw:
        s = dict(s)
        original = (s.get("text") or "").strip()
        cleaned = scrub_asr_text(original)
        s["text"] = cleaned
        if original and cleaned != original:
            s["scrubbed"] = True
            s["text_before_scrub"] = original
        alts = []
        for alt in s.get("asr_alternatives") or []:
            a = scrub_asr_text(alt)
            if a and a not in alts:
                alts.append(a)
        s["asr_alternatives"] = alts
        if cleaned:
            out.append(s)
    return out


def reformat_existing_transcripts(*, do_scrub: bool = False) -> int:
    """Rebuild readable .txt (and refresh turns) from existing JSON — no ASR re-run."""
    n = 0
    for jf in sorted(TXT_DIR.glob("*.json")):
        r = json.loads(jf.read_text(encoding="utf-8"))
        raw = r.get("segments") or []
        if do_scrub:
            # Prefer original text if we scrubbed before
            restored = []
            for s in raw:
                s = dict(s)
                if s.get("text_before_scrub"):
                    s["text"] = s["text_before_scrub"]
                restored.append(s)
            raw = scrub_segments(restored)
        kept, turns = clean_segments(raw)
        plain = " ".join(t["text"] for t in turns)
        r["segments"] = kept
        r["turns"] = turns
        r["text"] = format_dialogue(turns)
        r["scrubbed"] = bool(do_scrub)
        if "stats" in r and "duration_sec" in r["stats"]:
            speech = min(sum(t["end"] - t["start"] for t in turns), r["stats"]["duration_sec"])
            kws = [k[3:] for k in r["stats"] if k.startswith("kw:")]
            base = analyse(plain, r["stats"]["duration_sec"], speech, kws)
            for k, v in r["stats"].items():
                if k.startswith("kw:") or k in (
                    "channels",
                    "agent_segments",
                    "customer_segments",
                    "stt_source",
                ):
                    base[k] = v
            base["agent_segments"] = sum(1 for t in turns if t["speaker"] == SPEAKER_LEFT)
            base["customer_segments"] = sum(1 for t in turns if t["speaker"] == SPEAKER_RIGHT)
            base["scrubbed"] = bool(do_scrub)
            r["stats"] = base
        write_transcript_files(jf.with_suffix(""), r)
        n += 1
    return n


def process_file_moss(path: Path, asr, keywords: list[str]) -> dict:
    """MOSS full-mix diarize path (no L/R channel split)."""
    from moss_asr import MossTranscriber

    if not isinstance(asr, MossTranscriber):
        raise TypeError("process_file_moss expects MossTranscriber")
    tqdm.write(f"[stt] {path.name}: MOSS-Transcribe-Diarize (full mix)")
    raw_segments, raw_text, duration_hint = asr.transcribe_path(path)
    kept, turns = clean_segments(raw_segments)
    duration = max(duration_hint, max((t["end"] for t in turns), default=0.0))
    speech = min(sum(t["end"] - t["start"] for t in turns), duration) if duration else 0.0
    plain = " ".join(t["text"] for t in turns)
    dialogue = format_dialogue(turns)
    stats = analyse(plain, duration, speech, keywords)
    stats["channels"] = "moss-diarize"
    stats["stt_source"] = "input"
    stats["engine"] = "moss"
    stats["agent_segments"] = sum(1 for t in turns if t["speaker"] == SPEAKER_LEFT)
    stats["customer_segments"] = sum(1 for t in turns if t["speaker"] == SPEAKER_RIGHT)
    stats["raw_segments"] = len(raw_segments)
    stats["kept_segments"] = len(kept)
    stats["moss_raw_chars"] = len(raw_text)
    result = {
        "file": path.name,
        "layout": "moss-diarize",
        "engine": "moss",
        "model": asr.model_id,
        "stt_source": "input",
        "text": dialogue,
        "segments": kept,
        "turns": turns,
        "moss_raw": raw_text,
        "stats": stats,
    }
    write_transcript_files(TXT_DIR / path.stem, result)
    return result


def _other_speaker_covers(
    segments: list[dict], speaker: str, start: float, end: float, fraction: float = 0.9
) -> bool:
    """True when a different speaker occupies nearly this whole slice."""
    dur = end - start
    if dur <= 0.05:
        return False
    overlap = 0.0
    for other in segments:
        if (other.get("speaker") or "") == speaker:
            continue
        lo = max(start, float(other["start"]))
        hi = min(end, float(other["end"]))
        if hi > lo:
            overlap = max(overlap, hi - lo)
    return overlap >= dur * fraction


def _short_bleed_slice(
    text: str, start: float, end: float, speaker: str, segments: list[dict]
) -> bool:
    """A one- or two-word slice the other person is talking through.

    Re-decoding that window repeats a channel-bleed word. The other person's
    own turn already holds the speech, so the slice is dropped on any call.
    """
    if (end - start) > 2.4 or _word_count(text) > 2:
        return False
    return _other_speaker_covers(segments, speaker, start, end)


def _decode_slice(asr, chunk: np.ndarray, speaker: str, w0: float, w1: float) -> list[dict]:
    """Transcribe one channel slice. Times stay inside [w0, w1]."""
    if hasattr(asr, "_decode_span"):
        span = asr._decode_span(chunk, speaker)
        text = scrub_asr_text((span or {}).get("text") or "")
        if not text:
            return []
        return [
            {
                "start": w0,
                "end": w1,
                "text": text,
                "avg_logprob": (span or {}).get("avg_logprob"),
                "no_speech_prob": (span or {}).get("no_speech_prob"),
                "compression_ratio": (span or {}).get("compression_ratio"),
            }
        ]
    if not hasattr(asr, "_decode_channel"):
        return []
    decoded = asr._decode_channel(
        chunk,
        speaker,
        max_speech_s=max(3.0, w1 - w0),
        time_offset=w0,
        word_timestamps=False,
    )
    pieces: list[dict] = []
    for item in decoded:
        text = scrub_asr_text(item.get("text") or "")
        if not text:
            continue
        st = min(max(float(item["start"]), w0), w1 - 0.05)
        en = max(min(float(item["end"]), w1), st + 0.05)
        pieces.append(
            {
                "start": st,
                "end": en,
                "text": text,
                "avg_logprob": item.get("avg_logprob"),
                "no_speech_prob": item.get("no_speech_prob"),
                "compression_ratio": item.get("compression_ratio"),
            }
        )
    return pieces


def split_crossed_segments(
    segments: list[dict],
    chans: dict[str, np.ndarray],
    asr,
) -> list[dict]:
    """Cut a long segment where the other person starts, and decode each slice.

    Word times on these blocks collapse onto the start, so the whole sentence
    kept a 10–15s end and the reply sorted after it. Each slice is transcribed
    on its own. An empty tail drops the false end instead of covering the reply.
    """
    if not (hasattr(asr, "_decode_span") or hasattr(asr, "_decode_channel")) or len(segments) < 2:
        return segments
    out: list[dict] = []
    split_count = 0
    for seg in segments:
        start = float(seg["start"])
        end = float(seg["end"])
        speaker = seg.get("speaker") or ""
        audio = chans.get(speaker)
        if audio is None or end - start < 3.0:
            out.append(seg)
            continue
        cuts = sorted(
            {
                round(float(other["start"]), 2)
                for other in segments
                if other.get("speaker") != speaker
                and start + 0.2 < float(other["start"]) < end - 0.35
            }
        )
        if not cuts:
            out.append(seg)
            continue
        bounds = [start, *cuts, end]
        pieces: list[dict] = []
        dropped_bleed = 0
        for index in range(len(bounds) - 1):
            w0, w1 = bounds[index], bounds[index + 1]
            if w1 - w0 < 0.35:
                continue
            i0 = max(0, int(w0 * SR))
            i1 = min(len(audio), int(w1 * SR))
            if i1 - i0 < int(0.3 * SR):
                continue
            # A continuation starts just after the other person, so that reply
            # sorts between this speaker's earlier words and the rest.
            piece_start = w0 if index == 0 else round(w0 + 0.02, 2)
            if w1 - piece_start < 0.3:
                continue
            for decoded in _decode_slice(asr, audio[i0:i1], speaker, piece_start, w1):
                text = decoded["text"]
                st = round(float(decoded["start"]), 2)
                en = round(max(float(decoded["end"]), st + 0.05), 2)
                item = {
                    **{k: v for k, v in seg.items() if k != "words"},
                    "start": st,
                    "end": en,
                    "text": text,
                    "cross_split": True,
                }
                for key in ("avg_logprob", "no_speech_prob", "compression_ratio"):
                    if decoded.get(key) is not None:
                        item[key] = decoded[key]
                if is_junk_segment(item):
                    continue
                if _short_bleed_slice(text, st, en, speaker, segments):
                    dropped_bleed += 1
                    continue
                pieces.append(item)
        if not pieces:
            if dropped_bleed:
                split_count += 1
                continue
            out.append(seg)
            continue
        shortened = len(pieces) >= 2 or float(pieces[0]["end"]) < end - 0.35 or float(pieces[0]["start"]) > start + 0.2
        if shortened:
            out.extend(pieces)
            split_count += 1
        else:
            out.append(seg)
    if split_count:
        tqdm.write(f"[stt] split {split_count} turn(s) where the other person started")
        out.sort(key=lambda s: (float(s["start"]), float(s["end"]), s["speaker"]))
    return out


def process_file(
    path: Path,
    asr,
    top_db: float,
    keywords: list[str],
    swap_channels: bool = False,
) -> dict:
    n_ch = probe_channels(path)
    audio = load_audio(path, n_ch)
    duration = len(audio) / SR

    if audio.ndim == 2 and audio.shape[1] >= 2:
        left, right = audio[:, 0], audio[:, 1]
        if swap_channels:
            left, right = right, left
        chans = {SPEAKER_LEFT: left, SPEAKER_RIGHT: right}
        layout = "stereo"
    else:
        mono = audio if audio.ndim == 1 else audio[:, 0]
        tqdm.write(f"[warn] {path.name}: mono audio — labeling all speech as {SPEAKER_LEFT}")
        chans = {SPEAKER_LEFT: mono}
        layout = "mono"

    raw_segments: list[dict] = []
    for speaker, mono in chans.items():
        raw_segments.extend(transcribe_channel(mono, speaker, asr, top_db))
    raw_segments.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
    raw_segments = split_crossed_segments(raw_segments, chans, asr)
    kept, turns = clean_segments(raw_segments)

    # channel talk-time can overlap; clamp so silence_pct stays in [0, 100]
    speech = min(sum(t["end"] - t["start"] for t in turns), duration)
    plain = " ".join(t["text"] for t in turns)
    dialogue = format_dialogue(turns)
    stats = analyse(plain, duration, speech, keywords)
    stats["channels"] = layout
    stats["stt_source"] = "input"
    engine_name = getattr(asr, "engine_name", None)
    if engine_name is None:
        if asr.__class__.__name__ == "GemmaTranscriber":
            engine_name = "gemma"
        elif asr.__class__.__name__ == "Wav2Vec2Transcriber":
            engine_name = "wav2vec2"
        else:
            engine_name = "whisper"
    stats["engine"] = engine_name
    stats["agent_segments"] = sum(1 for t in turns if t["speaker"] == SPEAKER_LEFT)
    stats["customer_segments"] = sum(1 for t in turns if t["speaker"] == SPEAKER_RIGHT)
    stats["raw_segments"] = len(raw_segments)
    stats["kept_segments"] = len(kept)
    stats["low_confidence_segments"] = sum(
        1 for s in kept if s.get("asr_low_confidence")
    )
    stats["segments_with_alternatives"] = sum(
        1 for s in kept if s.get("asr_alternatives")
    )

    result = {
        "file": path.name,
        "layout": layout,
        "engine": engine_name,
        "model": getattr(asr, "model_id", None),
        "stt_source": "input",
        "text": dialogue,
        "segments": kept,
        "turns": turns,
        "stats": stats,
    }
    write_transcript_files(TXT_DIR / path.stem, result)
    return result


def fmt(sec: float) -> str:
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def write_summary(keywords: list[str]):
    rows = []
    for jf in sorted(TXT_DIR.glob("*.json")):
        try:
            r = json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[warn] skip summary {jf.name}: {exc}")
            continue
        if "file" not in r or "stats" not in r or "text" not in r:
            print(f"[warn] skip summary {jf.name}: missing QOC fields (file/stats/text)")
            continue
        rows.append({"file": r["file"], **r["stats"], "transcript": r["text"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "summary.csv", index=False, encoding="utf-8-sig")  # BOM so Excel shows Urdu
    try:
        df.to_excel(OUT_DIR / "summary.xlsx", index=False)
    except PermissionError:
        print("[warn] summary.xlsx is open in Excel; only summary.csv was updated")
    print(f"Summary: {len(df)} recordings, {df.duration_sec.sum() / 3600:.2f} h audio -> {OUT_DIR / 'summary.xlsx'}")


def pending_files(force: bool) -> list[Path]:
    settled = time.time() - 15  # skip files still being copied in
    files = sorted(p for p in INPUT_DIR.rglob("*")
                   if p.suffix.lower() in AUDIO_EXTS and p.stat().st_mtime < settled)
    if force:
        return files
    return [p for p in files if not (TXT_DIR / f"{p.stem}.json").exists()]


def resolve_stages(args) -> dict[str, bool]:
    """If any of --transcript/--llm is set, run only those; else defaults."""
    explicit = args.stage_transcript or args.stage_llm
    if explicit:
        return {
            "transcript": bool(args.stage_transcript),
            "llm": bool(args.stage_llm),
        }
    return {
        "transcript": True,
        "llm": LLM_ENABLED_DEFAULT,
    }


def run_batch(asr, args, keywords: list[str]) -> int:
    files = pending_files(args.force)
    tqdm.write(f"STT source: {INPUT_DIR} → {TXT_DIR}")
    for path in tqdm(files, desc="Transcript", unit="file"):
        try:
            process_file(
                path,
                asr,
                args.top_db,
                keywords,
                swap_channels=args.swap_channels,
            )
        except Exception as exc:
            tqdm.write(f"[error] {path.stem}: {exc}")
    if files:
        write_summary(keywords)
    return len(files)


def run_llm_stage(force: bool, model: str) -> tuple[int, int]:
    """Returns (succeeded, attempted). Reads STT JSON; writes llm_output/ only."""
    from llm_correct import make_corrector, pending_llm_stems, write_corrected

    corrector = make_corrector(model=model)
    stems = pending_llm_stems(TXT_DIR, LLM_TXT_DIR, force=force)
    ok = 0
    for stem in tqdm(stems, desc="LLM", unit="file"):
        jf = stem.with_suffix(".json")
        try:
            result = json.loads(jf.read_text(encoding="utf-8"))
            out = corrector.correct_result(result)
            write_corrected(
                LLM_TXT_DIR / stem.name,
                out,
                source_stem=stem.name,
            )
            tqdm.write(f"[ok] {LLM_TXT_DIR / stem.name}.txt")
            ok += 1
        except Exception as exc:
            tqdm.write(f"[error] {stem.name}: {exc}")
    return ok, len(stems)


def run_pipeline(args, stages: dict[str, bool]) -> None:
    keywords = []
    if KEYWORDS_FILE.exists():
        keywords = [
            k.strip()
            for k in KEYWORDS_FILE.read_text(encoding="utf-8").splitlines()
            if k.strip() and not k.startswith("#")
        ]

    print(
        "Stages: "
        + ", ".join(f"{k}={'on' if v else 'off'}" for k, v in stages.items())
    )

    if stages["transcript"]:
        asr = WhisperTranscriber(args.model, args.batch_size, args.beams)
        n = run_batch(asr, args, keywords)
        if n == 0:
            print(f"No new recordings for transcript in {INPUT_DIR} (use --force)")

    if stages["llm"]:
        ok, attempted = run_llm_stage(force=args.force, model=args.llm_model)
        if attempted == 0:
            print(f"No transcripts to correct from {TXT_DIR} (use --force)")
        else:
            print(f"LLM corrected {ok}/{attempted} file(s) -> {LLM_TXT_DIR}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", action="store_true", help="keep running and process new files as they arrive")
    ap.add_argument("--force", action="store_true", help="redo stages even if outputs already exist")
    ap.add_argument("--reformat", action="store_true",
                    help="rebuild readable .txt from existing JSON (no ASR / LLM)")
    ap.add_argument("--scrub", action="store_true",
                    help="rule-based ASR text scrub on existing JSON, then rebuild turns/.txt")
    # Stage selectors (if any set → only those; if none → full defaults from .env)
    ap.add_argument("--transcript", dest="stage_transcript", action="store_true",
                    help="stage: Whisper STT")
    ap.add_argument("--llm", dest="stage_llm", action="store_true",
                    help="stage: dialogue LLM + digit recovery → ./llm_output/")
    ap.add_argument(
        "--engine",
        choices=["whisper"],
        default="whisper",
        help="ASR engine (production: whisper → stt_output/)",
    )
    ap.add_argument("--model", default=WHISPER_MODEL, help="Whisper model id or local CT2 folder")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEFAULT, help="Whisper segments per GPU batch")
    ap.add_argument("--beams", type=int, default=BEAMS_DEFAULT, help="Whisper beam search width")
    ap.add_argument("--top-db", type=float, default=TOP_DB_DEFAULT, help="silence threshold; raise for noisy recordings")
    ap.add_argument("--swap-channels", action="store_true",
                    help="swap L/R if your layout is reversed (default: left=Agent, right=Customer)")
    ap.add_argument("--llm-model", default=LLM_MODEL,
                    help="LLM model id (ollama: qwen3.8:27b-iq4xs)")
    args = ap.parse_args()

    INPUT_DIR.mkdir(exist_ok=True)
    configure_output_dirs(args.engine, whisper_model=args.model)

    if args.scrub or args.reformat:
        n = reformat_existing_transcripts(do_scrub=bool(args.scrub))
        label = "Scrubbed + reformatted" if args.scrub else "Reformatted"
        print(f"{label} {n} transcript(s) in {TXT_DIR}")
        return

    stages = resolve_stages(args)
    run_pipeline(args, stages)
    if not args.watch:
        return
    print(f"Watching {INPUT_DIR} (Ctrl+C to stop)")
    args.force = False
    while True:
        time.sleep(10)
        run_pipeline(args, stages)


if __name__ == "__main__":
    main()
