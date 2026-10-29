"""Run MOSS-Transcribe-Diarize STT into stt_moss/ (isolated from Whisper .venv).

Prefer the MOSS venv:

  third_party\\MOSS-Transcribe-Diarize\\.venv\\Scripts\\python.exe run_moss_stt.py --force

Or after that venv is activated from QOC root:

  python run_moss_stt.py --force
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Vendored MOSS package on path (editable install also works)
_TP = ROOT / "third_party" / "MOSS-Transcribe-Diarize"
if _TP.is_dir() and str(_TP) not in sys.path:
    sys.path.insert(0, str(_TP))

from moss_asr import MossTranscriber  # noqa: E402

INPUT_DIR = Path(os.getenv("INPUT_DIR") or ROOT / "input")
OUT_DIR = Path(os.getenv("OUTPUT_DIR_MOSS") or ROOT / "stt_moss")
TXT_DIR = OUT_DIR / "transcripts"
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".amr", ".wma", ".mp4", ".3gp", ".webm"}


def _fmt(sec: float) -> str:
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def format_dialogue(turns: list[dict]) -> str:
    blocks = [
        f"{t['speaker']} [{_fmt(float(t['start']))} – {_fmt(float(t['end']))}]\n{(t.get('text') or '').strip()}"
        for t in turns
        if (t.get("text") or "").strip()
    ]
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_out(stem: Path, result: dict) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    text = result.get("text") or ""
    stem.with_suffix(".txt").write_text(
        text + ("\n" if text and not text.endswith("\n") else ""),
        encoding="utf-8",
    )
    stem.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def pending(force: bool) -> list[Path]:
    files = sorted(
        p for p in INPUT_DIR.rglob("*") if p.suffix.lower() in AUDIO_EXTS and p.is_file()
    )
    if force:
        return files
    return [p for p in files if not (TXT_DIR / f"{p.stem}.json").exists()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--file", type=str, default="", help="optional single filename under input/")
    args = ap.parse_args()

    TXT_DIR.mkdir(parents=True, exist_ok=True)
    files = pending(args.force)
    if args.file:
        target = INPUT_DIR / args.file
        if not target.is_file():
            # allow stem only
            hits = [p for p in files if p.stem == Path(args.file).stem or p.name == args.file]
            if not hits:
                raise SystemExit(f"Not found: {target}")
            files = hits
        else:
            files = [target]

    if not files:
        print(f"No files to process in {INPUT_DIR} (use --force)")
        return

    print(f"MOSS STT → {TXT_DIR} ({len(files)} file(s))")
    asr = MossTranscriber()
    for path in files:
        print(f"[moss] {path.name}…")
        try:
            segments, raw_text, duration = asr.transcribe_path(path)
            turns = [
                {
                    "start": s["start"],
                    "end": s["end"],
                    "speaker": s["speaker"],
                    "text": s["text"],
                }
                for s in segments
            ]
            dialogue = format_dialogue(turns)
            result = {
                "file": path.name,
                "layout": "moss-diarize",
                "engine": "moss",
                "model": asr.model_id,
                "text": dialogue,
                "segments": segments,
                "turns": turns,
                "moss_raw": raw_text,
                "stats": {
                    "duration_sec": round(duration, 1),
                    "engine": "moss",
                    "raw_segments": len(segments),
                },
            }
            write_out(TXT_DIR / path.stem, result)
            print(f"[ok] {TXT_DIR / path.stem}.txt ({len(turns)} turns)")
        except Exception as exc:
            print(f"[error] {path.name}: {exc}")
    print("Done.")


if __name__ == "__main__":
    main()
