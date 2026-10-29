# QOC — Local Urdu call pipeline

Stages on your machine:

1. **Cleanup** (optional only) — A/B / listening → `cleaned/`; **not** on the default STT path (raw audio wins for Whisper)
2. **Transcript** — Whisper `large-v3` (L/R channels) **or** MOSS-Transcribe-Diarize (full-mix diarize)
3. **Scrub** (optional) — rule-based text hygiene on STT JSON (no LLM)
4. **LLM** — dialogue correction + digit recovery → `llm_output/` (OpenRouter or Ollama)

### Layout (keep this hierarchy)

```
QOC/
  input/                 ← drop recordings
  cleaned/               ← optional cleanup WAVs
  stt_output/            ← Whisper STT
  stt_moss/              ← MOSS STT (does not overwrite Whisper)
  stt_wav2vec2/          ← wav2vec2 Urdu STT
  stt_gemma/             ← Gemma 4 E2B-IT local ASR
  llm_output/            ← LLM correction of the current STT engine
  frontend/              ← React UI (upload → STT → LLM → English bullets)
  api/                   ← FastAPI for the UI
  uploads/               ← UI audio uploads
  third_party/           ← upstream code (MOSS git clone)
  models/                ← large weights (download yourself; gitignored)
  transcribe.py          ← pipeline CLI
  moss_asr.py            ← MOSS adapter
  llm_correct.py         ← STT → LLM dialogue corrector
```

## Web UI (React)

Upload a call, choose STT + LLM, get English bullet points of what was discussed.

```powershell
# Terminal 1 — API (from repo root, venv on)
.\.venv\Scripts\Activate.ps1
pip install fastapi "uvicorn[standard]" python-multipart
uvicorn api.main:app --reload --port 8000

# Terminal 2 — frontend
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 — Vite proxies `/api` to port 8000.

## Setup

```powershell
cd C:\Users\Talha\Desktop\QOC
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
copy .env.example .env
# Edit .env: set LLM_API_KEY if using OpenRouter
```

Put call recordings in `input/` (stereo MP3/WAV).

## Commands (common)

```powershell
# Activate once per shell
.\.venv\Scripts\Activate.ps1

# 1) STT only — Whisper raw input/ → stt_output/transcripts/
python transcribe.py --transcript --force

# 1b) MOSS diarize → stt_moss/transcripts/  (after weights + moss venv — see below)
python transcribe.py --engine moss --transcript --force

# 1c) Gemma 4 E2B-IT → stt_gemma/transcripts/  (after weights — see below)
python transcribe.py --engine gemma --transcript --force

# 2) LLM only — reads current engine's STT JSON → llm_output/transcripts/
python transcribe.py --llm --force

# Full default pipeline (STT + LLM; cleanup off via .env)
python transcribe.py --force

# STT then LLM in one go
python transcribe.py --transcript --llm --force

# Rule-based scrub on existing STT (no models)
python transcribe.py --scrub

# Rebuild .txt / turns from existing JSON (after code/heuristic changes; no Whisper)
python transcribe.py --reformat --force

# Optional audio cleanup only (does not change default STT)
python transcribe.py --cleanup --force
```

### Useful overrides

```powershell
# Force STT from cleaned/ WAVs (usually worse — A/B only)
python transcribe.py --transcript --from-cleaned --force

# Explicit raw STT
python transcribe.py --transcript --no-from-cleaned --force

# LLM model override
python transcribe.py --llm --force --llm-model "qwen3:30b-a3b-instruct-2507-q4_K_M"

# Wav2Vec2 → stt_wav2vec2/transcripts/
python transcribe.py --engine wav2vec2 --transcript --force

# Gemma 4 E2B-IT → stt_gemma/transcripts/
python transcribe.py --engine gemma --transcript --force
```

| Flag | Meaning |
|------|---------|
| *(none)* | Defaults from `.env`: transcript on, `LLM_ENABLED`, cleanup off |
| `--transcript` | Whisper/wav2vec2/moss/gemma STT → engine folder (`stt_output/`, `stt_gemma/`, …) |
| `--llm` | Correct STT JSON → `llm_output/transcripts/` |
| `--scrub` | Rule-based ASR text hygiene on STT JSON |
| `--reformat` | Rebuild turns/`.txt` from STT JSON (no ASR / LLM) |
| `--cleanup` / `--enhance` | Optional denoise → `cleaned/` |
| `--from-cleaned` / `--no-from-cleaned` | STT source (default: raw `input/`) |
| `--force` | Redo even if outputs exist |
| `--llm-model` | Override `LLM_MODEL` |
| `--swap-channels` | Swap L/R if layout is reversed |

## LLM correction

**Local Ollama (default on this machine — RTX 4090):**

```env
LLM_BACKEND=ollama
LLM_MODEL=qwen3:30b-a3b-instruct-2507-q4_K_M
OLLAMA_HOST=http://127.0.0.1:11434
LLM_STRUCTURED_RECOVERY=true
```

```powershell
# Install from https://ollama.com if needed, then:
ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M
python transcribe.py --llm --force
```

Writes **`llm_output/transcripts/<name>.txt`** + `.json` — STT files stay untouched.

LLM corrects a **single** STT transcript (no multi-model merge). It uses both speakers and
earlier/later turns, fixes Agent→Customer display order when stereo clock lag inverts Q/A,
normalizes digits, and marks junk as `[unclear]`.
`LLM_STRUCTURED_RECOVERY=true` adds a CNIC/phone/year pass (CNIC group must total **13** digits — it will not invent missing digits).

**OpenRouter (cloud)** — sends transcript text off-machine:

```env
LLM_BACKEND=openrouter
LLM_API_BASE=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-v1-...
LLM_MODEL=qwen/qwen3-30b-a3b-instruct-2507
```

## Audio cleanup (optional)

Kept for listening / A/B. **Leave off for STT** (`ENHANCE=false`, `STT_FROM_CLEANED=false`).

```powershell
python transcribe.py --cleanup --force
python transcribe.py --cleanup --cleanup-target both --force
python transcribe.py --cleanup --cleanup-method deepfilter --df-atten-lim 12 --force
```

| `.env` | Meaning |
|--------|---------|
| `ENHANCE=true` | Include cleanup in default full pipeline (leave `false`) |
| `STT_FROM_CLEANED=true` | STT reads `cleaned/` (leave `false`) |
| `CLEANUP_METHOD` | `call` \| `light` \| `deepfilter` |
| `CLEANUP_TARGET` | `customer` \| `agent` \| `both` |

## Outputs

```
input/                       ← drop stereo recordings here
cleaned/                     ← optional cleanup WAVs only
  <name>_agent.wav
  <name>_customer.wav
  <name>_stereo.wav

stt_output/                  ← Whisper large-v3 (raw input/ by default)
  transcripts/<name>.txt
  transcripts/<name>.json
  summary.xlsx

stt_wav2vec2/                ← wav2vec2 Urdu (`--engine wav2vec2`)
  transcripts/<name>.txt
  transcripts/<name>.json

stt_gemma/                   ← Gemma 4 E2B-IT (`--engine gemma`)
  transcripts/<name>.txt
  transcripts/<name>.json

llm_output/                  ← dialogue LLM + digit recovery
  transcripts/<name>.txt
  transcripts/<name>.json
```

Overrides: `OUTPUT_DIR_STT`, `OUTPUT_DIR_CLEANUP`, `OUTPUT_DIR_LLM`, `OUTPUT_DIR_WHISPER_URDU`, `OUTPUT_DIR_WAV2VEC2`, `OUTPUT_DIR_GEMMA`.

## MOSS-Transcribe-Diarize (local)

Upstream: [GitHub](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize) · [HF](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)

**You download weights** (not committed):

```powershell
cd C:\Users\Talha\Desktop\QOC
pip install -U "huggingface_hub[cli]"
hf download OpenMOSS-Team/MOSS-Transcribe-Diarize --local-dir models\MOSS-Transcribe-Diarize
```

**Reuse the existing QOC `.venv`** (already has Torch 2.11 + Transformers 5.x — no second Torch download):

```powershell
cd C:\Users\Talha\Desktop\QOC
.\.venv\Scripts\Activate.ps1
pip install -e third_party\MOSS-Transcribe-Diarize --no-deps
# only if missing: pip install "av>=14" "soxr>=0.5" fastapi uvicorn python-multipart
```

Run STT (preferred helper; writes Agent/Customer from S01/S02):

```powershell
python run_moss_stt.py --force
# or: python transcribe.py --engine moss --transcript --force
```

Outputs → `stt_moss/transcripts/`. Whisper stays in `stt_output/`.

## Gemma 4 E2B-IT (local audio ASR)

Multimodal Google model with native speech recognition. Weights (~10 GB):

```powershell
cd C:\Users\Talha\Desktop\QOC
.\.venv\Scripts\Activate.ps1
hf download google/gemma-4-E2B-it --local-dir models\gemma-4-E2B-it
```

```powershell
python transcribe.py --engine gemma --transcript --force
```

Outputs → `stt_gemma/transcripts/`. Audio clips are capped at ~28 s (Gemma limit is 30 s); stereo is still L/R like Whisper.

## How STT works

**Whisper (default)**
- Decode stereo → **left = Agent**, **right = Customer**
- Whisper runs **twice** (one mono channel each)
- Segments sorted, scrubbed, rate-clamped, merged, overlap-reconstructed

**MOSS (`--engine moss`)**
- Full-mix diarize in one pass (no L/R split)
- Maps `[S01]`/`[S02]` → Agent/Customer (`MOSS_S01` / `MOSS_S02` in `.env`)

**Gemma (`--engine gemma`)**
- Stereo L/R like Whisper (Agent / Customer)
- Silence-split into ≤28 s mono clips, then multimodal ASR prompt per clip

## Quality notes

- Rough field accuracy on reviewed QOC calls: **~65–70 / 100** overall (Agent clearer; Customer phone + overlap weaker). Not formal WER.
- Prefer raw audio for Whisper; cleanup previously hurt A/B
- Long hold silence correctly yields no turns
- Fast overlapping speech after hold is the hardest case — `ASR_MAX_WORDS_PER_SEC` avoids crushing long answers into 1s crumbs; keep `WHISPER_MAX_SPEECH_S=6` (raising it fragmented turns)
- LLM must not invent CNIC/amounts; always spot-check digits
- Set `LLM_ENABLED=false` for STT-only default `python transcribe.py`
