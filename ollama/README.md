# Bundled Ollama (offline)

Portable Ollama inside this repo. **No internet** on production.

| Path | Purpose |
|------|---------|
| `ollama.exe` | CLI + server |
| `lib/` | NVIDIA CUDA 12 runners (+ CPU / Vulkan) |
| `models/` | Created on first `ensure-model` (not pre-shipped) |
| `start-ollama.ps1` | Start local server |
| `ensure-model.ps1` | Register `qwen3.8:27b-iq4xs` from local GGUF |
| `stop-ollama.ps1` | Stop server |

Weights are **not** duplicated here. The GGUF lives in `models\qwen3.8-27b-iq4xs\`. First `ensure-model.ps1` imports it into `ollama\models\` (~15 GB once). After that you may delete the GGUF to reclaim disk if you want.

## Start

**Preferred:** just run the API — FastAPI auto-starts this bundled server and ensures the model:

```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Manual (debug):

```powershell
.\ollama\start-ollama.ps1
.\ollama\ensure-model.ps1
```

Or: `.\start-qoc-stack.ps1`

Set `OLLAMA_AUTOSTART=false` in `.env` to disable API-managed start.

## Env

Scripts set `OLLAMA_MODELS=<repo>\ollama\models` and listen on `127.0.0.1:11434`.

```env
LLM_BACKEND=ollama
LLM_MODEL=qwen3.8:27b-iq4xs
OLLAMA_HOST=http://127.0.0.1:11434
```

## What was trimmed

- No pre-seeded `models\` blobs (duplicate of the GGUF)
- No `ollama app.exe` (GUI)
- No ROCm (AMD) / CUDA 13 stacks — CUDA 12 kept for NVIDIA
