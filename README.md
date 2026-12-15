# QOC — Urdu call QA (UI)

Local pipeline for Bank Alfalah-style call QA:

1. **STT** — Whisper large-v3 (faster-whisper CT2 in `models/whisper-large-v3`)
2. **LLM** — Qwen3.8 27B IQ4_XS via **bundled Ollama** (`ollama\`, tag `qwen3.8:27b-iq4xs`)
3. **Score** — post-call AI scorecard and dashboard

Primary workflow is the **React UI** (upload on Evaluate, then sign in). CLI `input/` is unused. People, agents, campaigns, and teams are on Directory.

### Layout

```
QOC/
  api/                 ← FastAPI
  frontend/            ← React UI
  ollama/              ← portable Ollama runtime (~1.2 GB; model imported on first ensure)
  models/
    whisper-large-v3/  ← STT weights
    qwen3.8-27b-iq4xs/ ← GGUF + Modelfile (source for ollama create)
  uploads/             ← UI audio
  runs/                ← completed sessions
  stt_cache/ llm_cache/ score_cache/
  config/              ← criteria, agent directory, transcript key
  .env                 ← local settings (gitignored; see .env.example)
  start-qoc-stack.ps1  ← start bundled Ollama + verify model
```

## Prerequisites

- NVIDIA driver on the host (GPU). **Prod target: NVIDIA A16** (16 GB per GPU; board may expose 4 GPUs)
- Python 3.11+ on the host (create a fresh `.venv` on prod — **do not** rely on copying `.venv`)
- **No system Ollama install** — use `ollama\` inside this folder
- Models + Ollama runtime are offline in the folder; **`pip install` needs network once** (or an offline wheel cache you bring yourself)
- Node.js only to **rebuild** the UI; not required at runtime if `frontend\dist` is already built

**A16 GPU policy:** keep `GPU_MODEL_POLICY=swap` so Whisper and Qwen never share the 16 GB card. Expect slower wall times than a 24 GB desktop GPU; quality matches if the same weights stay fully on GPU. Check `nvidia-smi` before/after first Force-fresh call. If the board has multiple GPUs, set `CUDA_VISIBLE_DEVICES` to one idle index.

## Production deploy (copy folder → run)

Copy `QOC` **without** `.venv` (include `ollama\`, `models\`, `frontend\dist`, `.env`). Keep the existing `config\data.key` on that machine. Replacing it makes sealed transcripts unreadable.

```powershell
cd C:\path\to\QOC

# 1) Python env (once per machine — needs pip/network or offline wheels)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Match your CUDA; example CUDA 12.8:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2) API + UI (auto-starts bundled Ollama; first boot may import GGUF in background)
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open **http://\<server-ip\>:8000**

On startup the API starts `ollama\ollama.exe serve` if needed and registers `LLM_MODEL` from the local GGUF when missing (background; first time ~minutes / ~15 GB into `ollama\models`). Disable with `OLLAMA_AUTOSTART=false`.

Confirm `.env` has the Config values below. If port `11434` is taken by another Ollama, stop it or change `OLLAMA_HOST`.

### Day-to-day

```powershell
cd C:\path\to\QOC
.\.venv\Scripts\Activate.ps1
uvicorn api.main:app --host 0.0.0.0 --port 8000
# Ollama starts/stops with the API when autostart is on
```

Optional manual scripts: `.\ollama\start-ollama.ps1` / `ensure-model.ps1` / `stop-ollama.ps1`

### If something fails

| Problem | Fix |
|--------|-----|
| UI blank / 503 | Build once: `cd frontend && npm.cmd run build` (needs Node) |
| pip / torch fails | Need network or pre-downloaded wheels; install torch for your CUDA first |
| Model not ready | Wait for background create, or `.\ollama\ensure-model.ps1`; check `/api/health` → `ollama.model_ready` |
| Port 11434 busy | Stop other Ollama, or change `OLLAMA_HOST` in `.env` to a free port |
| CUDA OOM / LLM very slow on A16 | Confirm `GPU_MODEL_POLICY=swap`; free other VRAM users; pin one GPU with `CUDA_VISIBLE_DEVICES`; watch `nvidia-smi` for CPU offload |
| Wrong GPU on multi-A16 | `nvidia-smi` then set `CUDA_VISIBLE_DEVICES` to a free 16 GB device |

### Dev UI (optional)

Hot reload: `cd frontend && npm.cmd run dev` → http://127.0.0.1:5173 (API still on :8000).

## Config

```env
WHISPER_MODEL=models/whisper-large-v3
LLM_BACKEND=ollama
LLM_MODEL=qwen3.8:27b-iq4xs
OLLAMA_HOST=http://127.0.0.1:11434
GPU_MODEL_POLICY=swap
# CUDA_VISIBLE_DEVICES=0
```

Details: [`ollama/README.md`](ollama/README.md), [`models/README.md`](models/README.md).

**PII:** the report hides card numbers and other sensitive numbers. The saved transcript stays readable by the local model. Cloud backends still mask before the request. Transcripts are sealed on disk with `config\data.key`.

## Settings

UI lists other STT/LLM options but they are **locked**. Only Whisper + local Qwen are selectable. Prefer **Cache on** for re-runs; **Force fresh** only for a cold STT/LLM/score pass.

## Rebuild notes

| Change | Rebuild frontend? |
|--------|-------------------|
| Frontend code | Yes (`cd frontend && npm run build`) then restart uvicorn |
| Backend only | No |
| `.env` only | No |

Built assets live in `frontend/dist` and are served by FastAPI at `/`.
