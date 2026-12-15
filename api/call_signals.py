"""Flags read from a finished call. The phrase list is the RFP examples."""

from __future__ import annotations

import re
from typing import Any

# Longer phrases first. English uses a word boundary. Urdu is the same three intents.
_PHRASES: tuple[tuple[str, str, bool], ...] = (
    ("cancel my card", "Cancel card", True),
    ("cancel the card", "Cancel card", True),
    ("fraud concern", "Fraud", True),
    ("speak to the manager", "Manager", True),
    ("speak to a manager", "Manager", True),
    ("speak to manager", "Manager", True),
    ("talk to the manager", "Manager", True),
    ("talk to a manager", "Manager", True),
    ("fraud", "Fraud", True),
    ("فراڈ", "Fraud", False),
    ("منیجر", "Manager", False),
    ("کارڈ کینسل", "Cancel card", False),
    ("کینسل", "Cancel card", False),
)

_THANKS = ("thank you", "thanks", "شکریہ", "appreciate", "grateful")
_SPEAKER = re.compile(r"^(Agent|Customer)\b", re.IGNORECASE)


def customer_text(dialogue: str) -> str:
    parts: list[str] = []
    for block in re.split(r"\n\s*\n", dialogue or ""):
        if _SPEAKER.match(block) and block.lower().startswith("customer"):
            parts.append(block)
    return "\n".join(parts)


def _contains(text: str, phrase: str, bounded: bool) -> bool:
    if not bounded:
        return phrase in text
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, flags=re.IGNORECASE) is not None


def read_signals(dialogue: str, insights: dict[str, Any] | None) -> dict[str, Any]:
    insights = insights if isinstance(insights, dict) else {}
    keywords = insights.get("keywords") if isinstance(insights.get("keywords"), list) else []
    extra = "\n".join(
        [
            str(insights.get("issue") or ""),
            str(insights.get("call_nature") or ""),
            str(insights.get("coaching") or ""),
            " ".join(str(word) for word in keywords),
        ]
    )
    blob = f"{dialogue or ''}\n{extra}".lower()
    flags: list[str] = []
    for phrase, label, bounded in _PHRASES:
        if label in flags:
            continue
        if _contains(blob, phrase.lower(), bounded):
            flags.append(label)
    sentiment = str(insights.get("sentiment") or "").strip().lower()
    customer = customer_text(dialogue).lower()
    thanks = sentiment == "pleasant" and any(phrase in customer for phrase in _THANKS)
    frustration = sentiment == "unpleasant" or bool(insights.get("mood_drop"))
    nature = f"{insights.get('issue') or ''} {insights.get('call_nature') or ''}".lower()
    escalation = "Manager" in flags or "escalat" in blob or "complaint" in nature
    return {
        "red_flags": flags,
        "escalation": escalation,
        "frustration": frustration,
        "appreciation": thanks,
        "issue": str(insights.get("issue") or "").strip(),
    }
