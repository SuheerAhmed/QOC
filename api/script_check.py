"""Check that saved script lines were said, in order, without another model call."""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z\u0600-\u06FF]{3,}")
_STOP = {
    "the", "and", "for", "that", "with", "this", "you", "your", "are", "was",
    "آپ", "جی", "ہیں", "ہے", "اور", "کے", "کی", "کا", "میں", "سے", "کو", "نے",
}


def script_steps(text: str) -> list[str]:
    lines = [line.strip(" \t-•") for line in (text or "").splitlines()]
    lines = [line for line in lines if line]
    if len(lines) == 1:
        parts = [part.strip() for part in re.split(r"[.۔!?]+", lines[0])]
        parts = [part for part in parts if len(part) >= 8]
        if len(parts) > 1:
            return parts[:40]
    return lines[:40]


def _words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(text) if word.lower() not in _STOP]


def _find(text: str, words: list[str], need: int, start: int) -> int | None:
    found = [idx for word in words if (idx := text.find(word, start)) >= 0]
    if len(found) < need:
        return None
    found.sort()
    span = need - 1
    for index in range(len(found) - span):
        if found[index + span] - found[index] <= 800:
            return found[index + span] + 1
    return None


def check_script(script: str, dialogue: str) -> dict:
    steps = script_steps(script)
    if not steps:
        return {"script_adherence": "not_set", "script_steps": []}
    haystack = (dialogue or "").lower()
    cursor = 0
    rows: list[dict] = []
    for step in steps:
        words = _words(step)
        need = 1 if len(words) <= 1 else max(1, (len(words) * 2 + 2) // 3)
        if not words:
            rows.append({"text": step, "said": False, "in_order": False})
            continue
        hit = _find(haystack, words, need, cursor)
        if hit is not None:
            rows.append({"text": step, "said": True, "in_order": True})
            cursor = hit
            continue
        earlier = _find(haystack, words, need, 0)
        if earlier is not None:
            rows.append({"text": step, "said": True, "in_order": False})
        else:
            rows.append({"text": step, "said": False, "in_order": False})
    said = [row for row in rows if row["said"]]
    if not said:
        status = "missed"
    elif all(row["said"] and row["in_order"] for row in rows):
        status = "followed"
    else:
        status = "partial"
    return {"script_adherence": status, "script_steps": rows}
