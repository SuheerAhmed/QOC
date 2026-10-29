# Third-party sources

Upstream code checked into / cloned under this folder. **Do not put model weights here.**

| Path | Source |
|------|--------|
| `MOSS-Transcribe-Diarize/` | https://github.com/OpenMOSS/MOSS-Transcribe-Diarize |

Weights live under `../models/` (see `models/README.md`).

### Install into existing QOC `.venv` (recommended)

Your QOC env already has Torch 2.11 + Transformers 5.x — install MOSS **without** pulling Torch again:

```powershell
cd C:\Users\Talha\Desktop\QOC
.\.venv\Scripts\Activate.ps1
pip install -e third_party\MOSS-Transcribe-Diarize --no-deps
python run_moss_stt.py --force
```
