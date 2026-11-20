"""QA analysis from corrected dialogue only (does not touch STT)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from api.customers import extract_customer_keys, record_customer_interaction
from api.metrics import call_handling_from_turns
from llm_correct import TranscriptCorrector, format_turns

ANALYZE_SYSTEM = """You are a QA analyst for Pakistani banking / BISP call-center calls.
The transcript is Urdu (often mixed with English). Respond in clear English.

Return ONLY one JSON object (no markdown fences) with this exact shape:
{
  "summary": "2-4 sentence English overview of the call",
  "bullets": ["5-10 short English bullets of what was discussed"],
  "satisfaction_score": 1-10,
  "satisfaction_rationale": "one short sentence",
  "product": "debit_card|credit_card|loan|account|insurance|remittance|bisp|other",
  "product_label": "human label e.g. Debit card",
  "product_summary": "1-2 sentences focused on the product issue/request",
  "nature_of_call": "complaint|inquiry|request|follow_up|feedback|other",
  "nature_label": "human label",
  "key_moments": [
    {"time": "mm:ss or approximate", "label": "short title", "detail": "what happened", "speaker": "Agent|Customer|Both"}
  ],
  "autoscore": {
    "overall": 0-100,
    "dimensions": {
      "greeting": 0-100,
      "verification_personalization": 0-100,
      "empathy": 0-100,
      "resolution": 0-100,
      "process_adherence": 0-100,
      "communication": 0-100
    },
    "coaching_insights": ["2-6 concrete coaching tips for the agent"]
  },
  "sentiment": {
    "customer": "positive|neutral|negative|mixed",
    "agent": "positive|neutral|negative|mixed",
    "arc": ["short English notes of sentiment shifts in order"]
  },
  "tone": {
    "customer": "short description",
    "agent": "short description"
  },
  "verification": {
    "personalization_used": true/false,
    "checks_performed": ["e.g. CNIC", "name", "DOB"],
    "checks_missing": ["expected but missing checks"],
    "notes": "short note"
  },
  "customer_name_hint": "name if clearly spoken else empty string"
}

Rules:
- Do not invent facts, IDs, or outcomes absent from the transcript.
- Prefer evidence from Agent questions + Customer answers + confirmations.
- satisfaction_score reflects likely customer satisfaction from the dialogue (not agent ego).
- autoscore is personalized coaching: score behavior visible in this call only.
- key_moments: 3-8 important beats (request, verification, hold, decision, close).
"""


def analyze_call(
    turns: list[dict],
    *,
    corrector: TranscriptCorrector | None = None,
    model: str | None = None,
    job_id: str | None = None,
    audio_path: Path | None = None,
    uploaded_at: str | None = None,
) -> dict[str, Any]:
    """Full QA package: LLM JSON + deterministic handling metrics + repeat customer."""
    c = corrector or TranscriptCorrector(model=model)
    dialogue = format_turns(turns)
    handling = call_handling_from_turns(
        turns, audio_path=audio_path, uploaded_at=uploaded_at
    )

    raw = _chat_analysis(c, dialogue)
    parsed = _parse_analysis_json(raw)
    if not parsed:
        # Fallback: keep old bullet-only behavior so UI never goes empty
        bullets = _parse_bullets(raw) if raw else []
        parsed = _empty_analysis(bullets)

    bullets = [str(b).strip() for b in (parsed.get("bullets") or []) if str(b).strip()]
    if not bullets:
        bullets = _parse_bullets(raw)

    # Customer identity / repeats from dialogue digits + LLM name hint
    keys = extract_customer_keys(dialogue)
    customer = record_customer_interaction(
        keys=keys,
        job_id=job_id or "anon",
        display_name=(parsed.get("customer_name_hint") or "").strip() or None,
    )

    return {
        "summary": str(parsed.get("summary") or "").strip(),
        "bullets": bullets,
        "satisfaction_score": _clamp_int(parsed.get("satisfaction_score"), 1, 10),
        "satisfaction_rationale": str(parsed.get("satisfaction_rationale") or "").strip(),
        "product": str(parsed.get("product") or "other").strip().lower(),
        "product_label": str(parsed.get("product_label") or parsed.get("product") or "Other").strip(),
        "product_summary": str(parsed.get("product_summary") or "").strip(),
        "nature_of_call": str(parsed.get("nature_of_call") or "other").strip().lower(),
        "nature_label": str(parsed.get("nature_label") or parsed.get("nature_of_call") or "Other").strip(),
        "key_moments": _normalize_moments(parsed.get("key_moments")),
        "autoscore": _normalize_autoscore(parsed.get("autoscore")),
        "sentiment": _normalize_sentiment(parsed.get("sentiment")),
        "tone": {
            "customer": str((parsed.get("tone") or {}).get("customer") or "").strip(),
            "agent": str((parsed.get("tone") or {}).get("agent") or "").strip(),
        },
        "verification": _normalize_verification(parsed.get("verification")),
        "customer": customer,
        "call_handling": handling,
    }


def summarize_dialogue_bullets(
    turns: list[dict],
    corrector: TranscriptCorrector | None = None,
    model: str | None = None,
) -> list[str]:
    """Back-compat: bullets only."""
    pack = analyze_call(turns, corrector=corrector, model=model)
    return list(pack.get("bullets") or [])


def _chat_analysis(c: TranscriptCorrector, dialogue: str) -> str:
    user = (
        "Analyze this call transcript and return the JSON object described in the system prompt.\n\n"
        f"{dialogue}"
    )
    messages = [
        {"role": "system", "content": ANALYZE_SYSTEM},
        {"role": "user", "content": user},
    ]
    # Analysis needs more headroom than short correction batches.
    # Groq caps completion tokens tightly — never bump above 900 there.
    prev = c.max_output_tokens
    api_base = (getattr(c, "api_base", None) or "").lower()
    if "groq.com" in api_base:
        c.max_output_tokens = min(prev, 900)
    else:
        c.max_output_tokens = max(prev, 3500)
    try:
        if c.backend == "ollama":
            return c._chat_ollama(messages)
        return c._chat_openai(messages)
    finally:
        c.max_output_tokens = prev


def _parse_analysis_json(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            return data if isinstance(data, dict) else None
        except ValueError:
            return None
    return None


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
    return [ln for ln in lines if not ln.lower().startswith(("here", "summary", "below", "{"))]


def _empty_analysis(bullets: list[str]) -> dict[str, Any]:
    return {
        "summary": " ".join(bullets[:2]) if bullets else "",
        "bullets": bullets,
        "satisfaction_score": None,
        "satisfaction_rationale": "",
        "product": "other",
        "product_label": "Other",
        "product_summary": "",
        "nature_of_call": "other",
        "nature_label": "Other",
        "key_moments": [],
        "autoscore": {
            "overall": None,
            "dimensions": {},
            "coaching_insights": [],
        },
        "sentiment": {"customer": "neutral", "agent": "neutral", "arc": []},
        "tone": {"customer": "", "agent": ""},
        "verification": {
            "personalization_used": False,
            "checks_performed": [],
            "checks_missing": [],
            "notes": "",
        },
        "customer_name_hint": "",
    }


def _clamp_int(v: Any, lo: int, hi: int) -> int | None:
    try:
        n = int(round(float(v)))
    except (TypeError, ValueError):
        return None
    return max(lo, min(hi, n))


def _normalize_moments(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw[:10]:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        detail = str(item.get("detail") or "").strip()
        if not label and not detail:
            continue
        out.append(
            {
                "time": str(item.get("time") or "").strip(),
                "label": label or "Moment",
                "detail": detail,
                "speaker": str(item.get("speaker") or "").strip(),
            }
        )
    return out


def _normalize_autoscore(raw: Any) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    dims_in = raw.get("dimensions") if isinstance(raw.get("dimensions"), dict) else {}
    dims = {}
    for key in (
        "greeting",
        "verification_personalization",
        "empathy",
        "resolution",
        "process_adherence",
        "communication",
    ):
        dims[key] = _clamp_int(dims_in.get(key), 0, 100)
    insights = [
        str(x).strip()
        for x in (raw.get("coaching_insights") or [])
        if str(x).strip()
    ][:8]
    return {
        "overall": _clamp_int(raw.get("overall"), 0, 100),
        "dimensions": dims,
        "coaching_insights": insights,
    }


def _normalize_sentiment(raw: Any) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    allowed = {"positive", "neutral", "negative", "mixed"}

    def one(v: Any) -> str:
        s = str(v or "neutral").strip().lower()
        return s if s in allowed else "neutral"

    arc = [str(x).strip() for x in (raw.get("arc") or []) if str(x).strip()][:8]
    return {
        "customer": one(raw.get("customer")),
        "agent": one(raw.get("agent")),
        "arc": arc,
    }


def _normalize_verification(raw: Any) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    return {
        "personalization_used": bool(raw.get("personalization_used")),
        "checks_performed": [str(x).strip() for x in (raw.get("checks_performed") or []) if str(x).strip()][:10],
        "checks_missing": [str(x).strip() for x in (raw.get("checks_missing") or []) if str(x).strip()][:10],
        "notes": str(raw.get("notes") or "").strip(),
    }
