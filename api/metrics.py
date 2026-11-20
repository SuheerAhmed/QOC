"""Deterministic call-handling metrics from dialogue turns (no STT changes)."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_HOLD_HINT = re.compile(
    r"(hold|ہول|ویٹ|wait|کال\s*پر|line\s*pe|لائن)",
    re.IGNORECASE,
)


def call_handling_from_turns(
    turns: list[dict],
    *,
    audio_path: Path | None = None,
    uploaded_at: str | None = None,
    short_gap_s: float = 3.0,
    hold_gap_s: float = 15.0,
) -> dict[str, Any]:
    """Estimate hold / silence / talk time from turn timestamps."""
    timed = []
    for t in turns:
        try:
            s, e = float(t["start"]), float(t["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if e > s:
            timed.append({**t, "start": s, "end": e})
    timed.sort(key=lambda x: (x["start"], x["end"]))

    if not timed:
        return {
            "call_datetime": _call_datetime(audio_path, uploaded_at),
            "convo_time_s": 0.0,
            "silent_break_count": 0,
            "silent_break_total_s": 0.0,
            "hold_time_s": 0.0,
            "hold_segments": 0,
            "agent_talk_s": 0.0,
            "customer_talk_s": 0.0,
        }

    span_start = timed[0]["start"]
    span_end = max(t["end"] for t in timed)
    convo = round(span_end - span_start, 2)

    agent_talk = 0.0
    cust_talk = 0.0
    for t in timed:
        dur = t["end"] - t["start"]
        if t.get("speaker") == "Agent":
            agent_talk += dur
        elif t.get("speaker") == "Customer":
            cust_talk += dur

    silent_n = 0
    silent_total = 0.0
    hold_n = 0
    hold_total = 0.0
    for i in range(len(timed) - 1):
        gap = timed[i + 1]["start"] - timed[i]["end"]
        if gap < short_gap_s:
            continue
        silent_n += 1
        silent_total += gap
        prev_text = str(timed[i].get("text") or "")
        # Long gap after an Agent hold/wait cue → count toward hold
        if gap >= hold_gap_s or (gap >= 8.0 and _HOLD_HINT.search(prev_text)):
            hold_n += 1
            hold_total += gap

    return {
        "call_datetime": _call_datetime(audio_path, uploaded_at),
        "convo_time_s": convo,
        "silent_break_count": silent_n,
        "silent_break_total_s": round(silent_total, 2),
        "hold_time_s": round(hold_total, 2),
        "hold_segments": hold_n,
        "agent_talk_s": round(agent_talk, 2),
        "customer_talk_s": round(cust_talk, 2),
    }


def _call_datetime(audio_path: Path | None, uploaded_at: str | None) -> str | None:
    if uploaded_at:
        return uploaded_at
    if audio_path and audio_path.is_file():
        ts = audio_path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    return None


def fmt_duration(seconds: float | int | None) -> str:
    if seconds is None:
        return "—"
    s = int(round(float(seconds)))
    m, sec = divmod(max(s, 0), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {sec}s"
    if m:
        return f"{m}m {sec}s"
    return f"{sec}s"
