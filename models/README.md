# Local model weights

Large checkpoints stay here (not under `third_party/`). Contents of each model folder are **gitignored** except this README and per-model download notes.

| Folder | Hugging Face id |
|--------|-----------------|
| `MOSS-Transcribe-Diarize/` | `OpenMOSS-Team/MOSS-Transcribe-Diarize` |

### Download MOSS weights (you run this)

```powershell
cd C:\Users\Talha\Desktop\QOC
.\.venv\Scripts\Activate.ps1   # or any env with huggingface_hub
pip install -U "huggingface_hub[cli]"
hf download OpenMOSS-Team/MOSS-Transcribe-Diarize --local-dir models\MOSS-Transcribe-Diarize
```

Then set in `.env`:

```env
MOSS_MODEL=models/MOSS-Transcribe-Diarize
```

(or leave the HF id and let Transformers cache under your user HF home).
