"""English call-summary bullets from a corrected dialogue transcript."""
from __future__ import annotations

import re

from llm_correct import TranscriptCorrector, format_turns

ANALYZE_SYSTEM = """You summarize Pakistani call-center conversations for an analyst.
The transcript is Urdu (and mixed English). Write ONLY in clear English.

Output rules:
- 5 to 12 bullet points covering what was mainly discussed.
- Each bullet is one short sentence or clause (no nested bullets).
- Focus on purpose of the call, key facts, requests, decisions, and outcomes.
- Do not invent details that are not in the transcript.
- Do not include timestamps, speaker labels, or Urdu script.
- Do not write a title, preamble, or closing.
- Start every line with "- ".
"""


def summarize_dialogue_bullets(
    turns: list[dict],
    corrector: TranscriptCorrector | None = None,
    model: str | None = None,
) -> list[str]:
    """Return English bullet strings (without leading '- ')."""
    c = corrector or TranscriptCorrector(model=model)
    dialogue = format_turns(turns)
    user = (
        "Summarize the main points of this call as English bullets.\n\n"
        f"{dialogue}"
    )
    messages = [
        {"role": "system", "content": ANALYZE_SYSTEM},
        {"role": "user", "content": user},
    ]
    if c.backend == "ollama":
        raw = c._chat_ollama(messages)
    else:
        raw = c._chat_openai(messages)
    return _parse_bullets(raw)


def _parse_bullets(raw: str) -> list[str]:
    lines: list[str] = []
    for line in (raw or "").splitlines():
        s = line.strip()
        if not s:
            continue
        s = re.sub(r"^[-*•]\s+", "", s)
        s = re.sub(r"^\d+[.)]\s+", "", s)
        if s:
            lines.append(s)
    # Drop accidental preambles
    return [ln for ln in lines if not ln.lower().startswith(("here", "summary", "below"))]
