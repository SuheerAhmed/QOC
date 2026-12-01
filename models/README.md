# Production model weights

Only the two runtime models ship under this folder (weights are gitignored).

| Folder | Role | Size (approx) |
|--------|------|----------------|
| `whisper-large-v3/` | faster-whisper CTranslate2 STT | ~2.9 GB |
| `qwen3.8-27b-iq4xs/` | Qwen3.8 27B IQ4_XS GGUF (+ Modelfile) | ~13.4 GB |

## STT

`.env`:

```env
WHISPER_MODEL=models/whisper-large-v3
```

The API loads this local folder offline (no Hugging Face download).

## LLM (bundled Ollama)

Use the portable runtime under [`../ollama/`](../ollama/README.md). First offline register (local GGUF → `ollama/models`, ~15 GB once):

```powershell
.\ollama\start-ollama.ps1
.\ollama\ensure-model.ps1
```

`.env`:

```env
LLM_BACKEND=ollama
LLM_MODEL=qwen3.8:27b-iq4xs
OLLAMA_HOST=http://127.0.0.1:11434
```

After a successful create you may delete the `.gguf` here to reclaim ~13 GB (keep the Modelfile only if you might recreate).

## Runtime note

Whisper loads **from this folder**. Qwen runs through **bundled** `ollama\` (not a system install). Copy the whole `QOC` tree — including `ollama\` and this `models\` folder — to the server. No internet required.

## GPU (prod A16)

Qwen3.8 27B IQ4_XS (~13–15 GB) plus Whisper large-v3 do **not** fit together in 16 GB. Production `.env` must use:

```env
GPU_MODEL_POLICY=swap
```

That unloads Ollama before STT and releases Whisper before the LLM. Do not set `resident` on A16.
