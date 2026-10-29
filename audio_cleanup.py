"""Audio cleanup for QOC stereo call recordings.

Writes review WAVs under ./cleaned/ (project root):
  <stem>_agent.wav
  <stem>_customer.wav
  <stem>_stereo.wav

Methods:
  call        — phone-call stack (default): de-clip → bandpass → denoise →
                presence EQ → AGC → peak limit  (tuned for cellular/VoIP)
  light       — milder high-pass + soft gate + peak normalize
  deepfilter  — DeepFilterNet3 alone (use DF_ATTEN_LIM_DB for gentler cut)

Targets:
  customer | agent | both  — which channels get cleanup (others are pass-through)
"""
from __future__ import annotations

import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, sosfiltfilt


def _env(key: str, default: str) -> str:
    v = os.getenv(key)
    return default if v is None or v.strip() == "" else v.strip()


def _env_float(key: str, default: float) -> float:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return default
    return float(v)


def _env_bool(key: str, default: bool) -> bool:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


SR = int(_env("SAMPLE_RATE", "16000"))
CLEANUP_METHOD = _env("CLEANUP_METHOD", "call").strip().lower()  # call | light | deepfilter
CLEANUP_TARGET = _env("CLEANUP_TARGET", "customer").strip().lower()  # customer|agent|both

# Shared / light knobs
CLEANUP_HIGHPASS_HZ = _env_float("CLEANUP_HIGHPASS_HZ", 100.0)
CLEANUP_PEAK = _env_float("CLEANUP_PEAK", 0.95)
CLEANUP_GATE_DB = _env_float("CLEANUP_GATE_DB", 12.0)  # 0 = gate off
CLEANUP_NOISE_PERCENTILE = _env_float("CLEANUP_NOISE_PERCENTILE", 20.0)

# Call-stack knobs (telephony-oriented)
CLEANUP_BAND_LOW_HZ = _env_float("CLEANUP_BAND_LOW_HZ", 120.0)
CLEANUP_BAND_HIGH_HZ = _env_float("CLEANUP_BAND_HIGH_HZ", 3800.0)
CLEANUP_PROP_DECREASE = _env_float("CLEANUP_PROP_DECREASE", 0.85)  # noisereduce strength
CLEANUP_STATIONARY = _env_bool("CLEANUP_STATIONARY", True)
CLEANUP_PRESENCE_DB = _env_float("CLEANUP_PRESENCE_DB", 4.0)  # lift consonants ~2–4 kHz
CLEANUP_PREEMPHASIS = _env_float("CLEANUP_PREEMPHASIS", 0.0)  # e.g. 0.97; 0 = off
CLEANUP_MUD_CUT_DB = _env_float("CLEANUP_MUD_CUT_DB", 0.0)  # cut muddy ~300 Hz (phone boxiness)
CLEANUP_TARGET_RMS = _env_float("CLEANUP_TARGET_RMS", 0.10)  # speech-loudness target
CLEANUP_COMP_THRESHOLD = _env_float("CLEANUP_COMP_THRESHOLD", 0.25)
CLEANUP_COMP_RATIO = _env_float("CLEANUP_COMP_RATIO", 3.0)
CLEANUP_USE_DF = _env_bool("CLEANUP_USE_DF", True)  # optional DF stage inside "call"
# Gentler DF default inside call stack (full strength previously hurt A/B)
_CALL_DF_ATTEN = os.getenv("DF_ATTEN_LIM_DB", "10").strip()
CALL_DF_ATTEN_LIM_DB: float | None = float(_CALL_DF_ATTEN) if _CALL_DF_ATTEN else 10.0

DF_MODEL = _env("DF_MODEL", "DeepFilterNet3")
_DF_ATTEN = os.getenv("DF_ATTEN_LIM_DB", "").strip()
DF_ATTEN_LIM_DB: float | None = float(_DF_ATTEN) if _DF_ATTEN else None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _match_length(y: np.ndarray, n: int) -> np.ndarray:
    if len(y) < n:
        return np.pad(y, (0, n - len(y))).astype(np.float32)
    if len(y) > n:
        return y[:n].astype(np.float32)
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def soft_declip(mono: np.ndarray, limit: float = 0.98) -> np.ndarray:
    """Tanh soft-clip so clipped phone peaks don't stay hard-distorted."""
    x = mono.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(x))) or 1.0
    if peak <= limit:
        return x
    # Scale into soft region then restore roughly to limit
    y = np.tanh(x * (1.2 / peak)) * limit
    return y.astype(np.float32)


def butter_filter(
    mono: np.ndarray,
    sr: int,
    low_hz: float = 0.0,
    high_hz: float = 0.0,
    order: int = 4,
) -> np.ndarray:
    """Band / high / low pass via Butterworth SOS (zero-phase)."""
    if mono.size == 0:
        return mono.astype(np.float32, copy=False)
    nyq = 0.5 * sr
    x = mono.astype(np.float64)
    if low_hz > 0 and high_hz > 0:
        lo = max(low_hz / nyq, 1e-5)
        hi = min(high_hz / nyq, 0.999)
        if not (lo < hi):
            return mono.astype(np.float32, copy=False)
        sos = butter(order, [lo, hi], btype="band", output="sos")
    elif low_hz > 0:
        sos = butter(order, max(low_hz / nyq, 1e-5), btype="high", output="sos")
    elif high_hz > 0:
        sos = butter(order, min(high_hz / nyq, 0.999), btype="low", output="sos")
    else:
        return mono.astype(np.float32, copy=False)
    return sosfiltfilt(sos, x).astype(np.float32)


def highpass(mono: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    return butter_filter(mono, sr, low_hz=cutoff_hz)


def peak_normalize(mono: np.ndarray, peak: float = 0.95) -> np.ndarray:
    if mono.size == 0 or peak <= 0:
        return mono.astype(np.float32, copy=False)
    x = mono.astype(np.float32, copy=False)
    m = float(np.max(np.abs(x))) or 1.0
    return (x * (peak / m)).astype(np.float32)


def soft_limit(mono: np.ndarray, limit: float = 0.95) -> np.ndarray:
    """Soft-clip peaks; small samples stay ~unchanged (no global peak normalize)."""
    if mono.size == 0 or limit <= 0:
        return mono.astype(np.float32, copy=False)
    x = mono.astype(np.float32, copy=False)
    # tanh(x/limit)*limit ≈ x for |x| << limit, asymptotes to ±limit
    return (limit * np.tanh(x / max(limit, 1e-6))).astype(np.float32)


def soft_spectral_gate(
    mono: np.ndarray,
    sr: int,
    gate_db: float = 12.0,
    noise_percentile: float = 20.0,
) -> np.ndarray:
    """Attenuate bins near the estimated noise floor; keep speech mostly intact."""
    if mono.size == 0 or gate_db <= 0:
        return mono.astype(np.float32, copy=False)

    n_fft = 512
    hop = 128
    stft = librosa.stft(mono.astype(np.float32), n_fft=n_fft, hop_length=hop)
    mag = np.abs(stft)
    floor = np.percentile(mag, noise_percentile, axis=1, keepdims=True)
    floor = np.maximum(floor, 1e-8)
    ratio = mag / floor
    thr = 10.0 ** (gate_db / 20.0)
    mask = ratio / (ratio + thr)
    mask = np.clip(mask, 0.05, 1.0)
    cleaned = librosa.istft(stft * mask, hop_length=hop, length=len(mono))
    return cleaned.astype(np.float32)


def reduce_noise(
    mono: np.ndarray,
    sr: int,
    prop_decrease: float = 0.85,
    stationary: bool = True,
) -> np.ndarray:
    """Spectral gating via noisereduce (falls back to soft_spectral_gate)."""
    if mono.size == 0 or prop_decrease <= 0:
        return mono.astype(np.float32, copy=False)
    try:
        import noisereduce as nr

        y = nr.reduce_noise(
            y=mono.astype(np.float32),
            sr=sr,
            stationary=stationary,
            prop_decrease=float(np.clip(prop_decrease, 0.0, 1.0)),
            n_fft=1024,
            hop_length=256,
        )
        return np.asarray(y, dtype=np.float32)
    except Exception as exc:
        print(f"[warn] noisereduce unavailable ({exc.__class__.__name__}); using soft gate")
        return soft_spectral_gate(mono, sr, gate_db=18.0, noise_percentile=15.0)


def preemphasis(mono: np.ndarray, coef: float = 0.97) -> np.ndarray:
    """First-order pre-emphasis: y[n] = x[n] - coef * x[n-1] (lifts HF for phone speech)."""
    if mono.size == 0 or coef <= 0:
        return mono.astype(np.float32, copy=False)
    return librosa.effects.preemphasis(mono.astype(np.float32), coef=float(coef)).astype(np.float32)


def presence_boost(
    mono: np.ndarray,
    sr: int,
    gain_db: float = 4.0,
    mud_cut_db: float = 0.0,
) -> np.ndarray:
    """EQ for phone intelligibility: optional mud cut + consonant presence lift."""
    if mono.size == 0 or (abs(gain_db) < 0.1 and abs(mud_cut_db) < 0.1):
        return mono.astype(np.float32, copy=False)
    n_fft = 1024
    hop = 256
    stft = librosa.stft(mono.astype(np.float32), n_fft=n_fft, hop_length=hop)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    gain_db_curve = np.zeros_like(freqs)
    # Cut boxy low-mids (~250–450 Hz) so vowels don't mask consonants
    if abs(mud_cut_db) >= 0.1:
        mud = np.exp(-0.5 * ((freqs - 320.0) / 120.0) ** 2)
        gain_db_curve -= abs(mud_cut_db) * mud
    # Presence / brilliance for fricatives (س، ش، ت، چ) — wider than before
    if abs(gain_db) >= 0.1:
        presence = np.exp(-0.5 * ((freqs - 2800.0) / 1100.0) ** 2)
        brilliance = 0.45 * np.exp(-0.5 * ((freqs - 4500.0) / 800.0) ** 2)
        gain_db_curve += gain_db * (presence + brilliance)
    gain = 10.0 ** (gain_db_curve / 20.0)
    boosted = librosa.istft(stft * gain[:, None], hop_length=hop, length=len(mono))
    return boosted.astype(np.float32)


def compress_agc(
    mono: np.ndarray,
    sr: int,
    threshold: float = 0.25,
    ratio: float = 3.0,
    target_rms: float = 0.10,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Mild frame compressor + clamped speech loudness match."""
    if mono.size == 0:
        return mono.astype(np.float32, copy=False)
    x = mono.astype(np.float32, copy=False)
    hop = max(int(sr * hop_ms / 1000.0), 1)
    frame = hop * 2
    rms = librosa.feature.rms(y=x, frame_length=frame, hop_length=hop)[0]
    thr = max(threshold, 1e-6)
    frame_gain = np.ones_like(rms)
    over = rms > thr
    frame_gain[over] = (thr / np.maximum(rms[over], 1e-8)) ** (
        1.0 - 1.0 / max(ratio, 1.0)
    )
    if frame_gain.size >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        frame_gain = np.convolve(frame_gain, kernel, mode="same")
    sample_gain = np.repeat(frame_gain, hop)[: len(x)]
    if len(sample_gain) < len(x):
        sample_gain = np.pad(sample_gain, (0, len(x) - len(sample_gain)), mode="edge")
    y = x * sample_gain.astype(np.float32)

    # Speech-ish frames only; clamp makeup gain so AGC cannot explode/crush
    energies = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    if energies.size and target_rms > 0:
        floor = float(np.percentile(energies, 40))
        speech = energies[energies >= max(floor, 1e-6)]
        speech_rms = float(np.percentile(speech, 75)) if speech.size else float(np.percentile(energies, 75))
        if speech_rms > 1e-6:
            makeup = float(np.clip(target_rms / speech_rms, 0.6, 2.5))
            y = y * makeup
    return y.astype(np.float32)


def light_clean(
    mono: np.ndarray,
    sr: int = SR,
    highpass_hz: float = CLEANUP_HIGHPASS_HZ,
    peak: float = CLEANUP_PEAK,
    gate_db: float = CLEANUP_GATE_DB,
    noise_percentile: float = CLEANUP_NOISE_PERCENTILE,
) -> np.ndarray:
    y = highpass(mono, sr, highpass_hz)
    y = soft_spectral_gate(y, sr, gate_db=gate_db, noise_percentile=noise_percentile)
    y = peak_normalize(y, peak=peak)
    return _match_length(y, len(mono))


def call_clean(
    mono: np.ndarray,
    sr: int = SR,
    *,
    band_low: float = CLEANUP_BAND_LOW_HZ,
    band_high: float = CLEANUP_BAND_HIGH_HZ,
    prop_decrease: float = CLEANUP_PROP_DECREASE,
    stationary: bool = CLEANUP_STATIONARY,
    presence_db: float = CLEANUP_PRESENCE_DB,
    mud_cut_db: float = CLEANUP_MUD_CUT_DB,
    preemph: float = CLEANUP_PREEMPHASIS,
    target_rms: float = CLEANUP_TARGET_RMS,
    comp_threshold: float = CLEANUP_COMP_THRESHOLD,
    comp_ratio: float = CLEANUP_COMP_RATIO,
    peak: float = CLEANUP_PEAK,
    df_enhancer=None,
) -> np.ndarray:
    """Phone-call stack: light denoise + mild EQ; preserve speech level."""
    n = len(mono)
    y = soft_declip(mono)
    y = butter_filter(y, sr, low_hz=band_low, high_hz=band_high)
    y = reduce_noise(y, sr, prop_decrease=prop_decrease, stationary=stationary)
    if df_enhancer is not None:
        y = df_enhancer(y)
        y = butter_filter(y, sr, low_hz=band_low, high_hz=band_high)
    # Pre-emphasis optional; keep mild — strong coef + EQ previously crushed levels
    if preemph > 0:
        y = preemphasis(y, coef=preemph)
    y = presence_boost(y, sr, gain_db=presence_db, mud_cut_db=mud_cut_db)
    y = compress_agc(
        y,
        sr,
        threshold=comp_threshold,
        ratio=comp_ratio,
        target_rms=target_rms,
    )
    y = soft_limit(y, limit=peak)
    return _match_length(y, n)


class LightCleaner:
    def __init__(
        self,
        highpass_hz: float = CLEANUP_HIGHPASS_HZ,
        peak: float = CLEANUP_PEAK,
        gate_db: float = CLEANUP_GATE_DB,
        noise_percentile: float = CLEANUP_NOISE_PERCENTILE,
        sr: int = SR,
    ):
        self.highpass_hz = highpass_hz
        self.peak = peak
        self.gate_db = gate_db
        self.noise_percentile = noise_percentile
        self.sr = sr
        print(
            f"Light cleanup | hp={highpass_hz}Hz peak={peak} "
            f"gate={gate_db}dB noise_pctl={noise_percentile}"
        )

    def __call__(self, mono: np.ndarray) -> np.ndarray:
        return light_clean(
            mono,
            sr=self.sr,
            highpass_hz=self.highpass_hz,
            peak=self.peak,
            gate_db=self.gate_db,
            noise_percentile=self.noise_percentile,
        )


class CallCleaner:
    """Phone-call enhancement: classical stack + optional gentler DeepFilterNet."""

    def __init__(
        self,
        use_df: bool = CLEANUP_USE_DF,
        df_model: str | None = None,
        df_atten_lim: float | None = None,
        sr: int = SR,
    ):
        self.sr = sr
        self.df = None
        if use_df:
            atten = df_atten_lim if df_atten_lim is not None else CALL_DF_ATTEN_LIM_DB
            self.df = DeepFilterNet3Enhancer(
                model_name=df_model or DF_MODEL,
                atten_lim_db=atten,
            )
        print(
            f"Call cleanup | band={CLEANUP_BAND_LOW_HZ}-{CLEANUP_BAND_HIGH_HZ}Hz "
            f"nr={CLEANUP_PROP_DECREASE} pre={CLEANUP_PREEMPHASIS} "
            f"presence=+{CLEANUP_PRESENCE_DB}dB mud=-{CLEANUP_MUD_CUT_DB}dB "
            f"rms={CLEANUP_TARGET_RMS} df={'on' if self.df else 'off'}"
        )

    def __call__(self, mono: np.ndarray) -> np.ndarray:
        return call_clean(mono, sr=self.sr, df_enhancer=self.df)


# ---------------------------------------------------------------------------
# DeepFilterNet (optional)
# ---------------------------------------------------------------------------

def _patch_torchaudio_for_deepfilternet() -> None:
    """deepfilternet 0.5.x imports torchaudio.backend, removed in torchaudio 2.9+."""
    if "torchaudio.backend.common" in sys.modules:
        return

    @dataclass
    class AudioMetaData:
        sample_rate: int
        num_frames: int
        num_channels: int
        bits_per_sample: int = 16
        encoding: str = ""

    backend = types.ModuleType("torchaudio.backend")
    common = types.ModuleType("torchaudio.backend.common")
    common.AudioMetaData = AudioMetaData
    backend.common = common
    sys.modules["torchaudio.backend"] = backend
    sys.modules["torchaudio.backend.common"] = common


class DeepFilterNet3Enhancer:
    """Local DeepFilterNet3 speech enhancement (48 kHz model, I/O at 16 kHz)."""

    def __init__(self, model_name: str = DF_MODEL, atten_lim_db: float | None = DF_ATTEN_LIM_DB):
        _patch_torchaudio_for_deepfilternet()
        from df.enhance import enhance, init_df  # lazy: heavy + needs compat shim

        self._enhance = enhance
        self.atten_lim_db = atten_lim_db
        self.model, self.df_state, _ = init_df(
            model_base_dir=model_name,
            config_allow_defaults=True,
            log_level="error",
        )
        self.model_sr = int(self.df_state.sr())
        lim = f"atten_lim={atten_lim_db}dB" if atten_lim_db is not None else "full strength"
        print(f"DeepFilterNet ({model_name}) on {DEVICE} | model_sr={self.model_sr} | {lim}")

    @torch.inference_mode()
    def __call__(self, mono: np.ndarray) -> np.ndarray:
        if mono.size == 0:
            return mono.astype(np.float32, copy=False)
        x = mono.astype(np.float32, copy=False)
        peak = float(np.max(np.abs(x))) or 1.0
        if peak > 1.0:
            x = x / peak
        if self.model_sr != SR:
            x48 = librosa.resample(x, orig_sr=SR, target_sr=self.model_sr)
        else:
            x48 = x
        tensor = torch.from_numpy(x48).unsqueeze(0)  # [1, T]
        out = self._enhance(self.model, self.df_state, tensor, atten_lim_db=self.atten_lim_db)
        y48 = out.squeeze(0).detach().cpu().numpy().astype(np.float32)
        if self.model_sr != SR:
            y = librosa.resample(y48, orig_sr=self.model_sr, target_sr=SR)
        else:
            y = y48
        return _match_length(y, len(mono))


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------

def make_cleaner(
    method: str | None = None,
    df_model: str | None = None,
    df_atten_lim: float | None = None,
):
    """Build the cleaner callable for CLEANUP_METHOD / CLI overrides."""
    method = (method or CLEANUP_METHOD).strip().lower()
    if method in ("deepfilter", "df", "deepfilternet", "deepfilternet3"):
        return DeepFilterNet3Enhancer(
            model_name=df_model or DF_MODEL,
            atten_lim_db=df_atten_lim if df_atten_lim is not None else DF_ATTEN_LIM_DB,
        )
    if method in ("light", "gentle", "basic"):
        return LightCleaner()
    if method in ("call", "phone", "telephony", "strong"):
        return CallCleaner(
            use_df=CLEANUP_USE_DF,
            df_model=df_model or DF_MODEL,
            df_atten_lim=df_atten_lim if df_atten_lim is not None else CALL_DF_ATTEN_LIM_DB,
        )
    raise ValueError(f"Unknown CLEANUP_METHOD={method!r} (use call|light|deepfilter)")


def should_clean_label(label: str, target: str | None = None) -> bool:
    """Whether this speaker channel should receive cleanup (vs pass-through)."""
    target = (target or CLEANUP_TARGET).strip().lower()
    tag = label.strip().lower()
    if target == "both":
        return True
    if target in ("customer", "right"):
        return tag in ("customer", "right")
    if target in ("agent", "left"):
        return tag in ("agent", "left")
    return True


def channel_wav_path(cleanup_dir: Path, stem: str, label: str) -> Path:
    return cleanup_dir / f"{stem}_{label.lower()}.wav"


def stereo_wav_path(cleanup_dir: Path, stem: str) -> Path:
    return cleanup_dir / f"{stem}_stereo.wav"


def load_cached_wav(path: Path, expected_len: int | None = None, sr: int = SR) -> np.ndarray:
    y, file_sr = sf.read(path, dtype="float32", always_2d=False)
    y = np.asarray(y, dtype=np.float32)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    if expected_len is not None:
        if len(y) < expected_len:
            y = np.pad(y, (0, expected_len - len(y)))
        elif len(y) > expected_len:
            y = y[:expected_len]
    return y.astype(np.float32)


def cleanup_and_cache(
    path: Path,
    channels: dict[str, np.ndarray],
    cleaner,
    cleanup_dir: Path,
    *,
    force: bool = False,
    target: str | None = None,
    write_pass_through: bool = True,
) -> dict[str, np.ndarray]:
    """Clean selected channels; write WAVs under cleanup_dir; return audio dict."""
    cleanup_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, np.ndarray] = {}
    for label, audio in channels.items():
        cache = channel_wav_path(cleanup_dir, path.stem, label)
        do_clean = cleaner is not None and should_clean_label(label, target)

        if (
            do_clean
            and cache.exists()
            and not force
            and cache.stat().st_mtime >= path.stat().st_mtime
        ):
            out[label] = load_cached_wav(cache, expected_len=len(audio))
            continue

        if not do_clean:
            out[label] = audio.astype(np.float32, copy=False)
            if write_pass_through:
                sf.write(cache, out[label], SR, subtype="PCM_16")
            continue

        y = cleaner(audio)
        sf.write(cache, y, SR, subtype="PCM_16")
        out[label] = y
    return out


def write_stereo_mix(
    cleanup_dir: Path,
    stem: str,
    cleaned: dict[str, np.ndarray],
    left_label: str,
    right_label: str,
) -> Path | None:
    if left_label not in cleaned or right_label not in cleaned:
        return None
    n = max(len(cleaned[left_label]), len(cleaned[right_label]))
    L = np.pad(cleaned[left_label], (0, n - len(cleaned[left_label])))
    R = np.pad(cleaned[right_label], (0, n - len(cleaned[right_label])))
    stereo_path = stereo_wav_path(cleanup_dir, stem)
    sf.write(stereo_path, np.stack([L, R], axis=1), SR, subtype="PCM_16")
    return stereo_path
