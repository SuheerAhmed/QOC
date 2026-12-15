"""QACE secondary re-evaluation: AI parameter scores vs QACC, revised score, evidence.

STT/LLM-correct are upstream; this module only scores corrected dialogue.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from api.criteria import get_template
from llm_correct import TranscriptCorrector, format_turns

OUTCOMES = ("compliant", "partial", "non_compliant", "not_applicable", "uncertain")

CLASSIFICATIONS = {
    "no_discrepancy": "No discrepancy identified",
    "discrepancy_score_impact": "Discrepancy identified — score impact",
    "discrepancy_no_score_impact": "Discrepancy identified — no overall score impact",
    "pending_review": "Pending review",
    "unable_to_evaluate": "Unable to evaluate",
    "evaluation_completed": "Evaluation completed",
}

CONFIDENCE_REVIEW_THRESHOLD = 0.55
# Bump when scoring prompt / rubrics change so score cache invalidates.
# Bump when scoring prompt / PII-on-cloud behavior changes.
SCORING_PROMPT_VERSION = "v9-kyc-split"
# Groq completion cap (~900) cannot fit a full 9-param evidence JSON in one shot.
_GROQ_PARAM_CHUNK = 3
_GROQ_MAX_OUT = 900

_ROOT = Path(__file__).resolve().parents[1]
SCORE_CACHE_DIR = Path(os.getenv("SCORE_CACHE_DIR", str(_ROOT / "score_cache")))
SCORE_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def reevaluate_call(
    turns: list[dict],
    *,
    call_category: str,
    qacc_scores: dict[str, Any],
    qacc_overall: float | None,
    corrector: TranscriptCorrector,
    call_id: str | None = None,
    officer_id: str | None = None,
    officer_name: str | None = None,
    force_score: bool = False,
) -> dict[str, Any]:
    """Run FR-03..FR-08 for one call. Returns full re-evaluation payload."""
    template = get_template(call_category)
    dialogue = format_turns(turns)
    if not (dialogue or "").strip():
        return _unable(
            template,
            reason="No usable transcript after STT/LLM correction",
            call_id=call_id,
            officer_id=officer_id,
            officer_name=officer_name,
            qacc_scores=qacc_scores,
            qacc_overall=qacc_overall,
        )

    ai_raw, score_cache, score_cache_key = _score_with_llm(
        corrector, dialogue, template, force_score=force_score
    )
    ai_params = _normalize_ai_parameters(ai_raw, template)
    qacc_norm = _normalize_qacc_scores(qacc_scores, template)

    comparisons = []
    needs_review = False
    for param in template["parameters"]:
        pid = param["id"]
        ai = ai_params.get(pid) or _blank_ai(param)
        qacc = qacc_norm.get(pid) or _blank_qacc(param)
        if ai.get("outcome") == "uncertain" or float(ai.get("confidence") or 0) < CONFIDENCE_REVIEW_THRESHOLD:
            needs_review = True
        cmp = _compare_parameter(param, qacc, ai)
        comparisons.append(cmp)

    ai_overall = _overall_from_params(
        [
            {
                "max_points": p["max_points"],
                "score": (ai_params.get(p["id"]) or {}).get("score"),
                "outcome": (ai_params.get(p["id"]) or {}).get("outcome"),
            }
            for p in template["parameters"]
        ]
    )
    qacc_calc = _overall_from_params(
        [
            {
                "max_points": p["max_points"],
                "score": (qacc_norm.get(p["id"]) or {}).get("score"),
                "outcome": (qacc_norm.get(p["id"]) or {}).get("outcome"),
            }
            for p in template["parameters"]
        ]
    )
    # Prefer submitted overall when present; else derived from parameter scores
    original_overall = (
        float(qacc_overall)
        if qacc_overall is not None
        else qacc_calc
    )

    discrepant = [c for c in comparisons if c["discrepancy"]]
    proposed = _proposed_revised_score(comparisons, template)
    score_impact = abs((proposed if proposed is not None else original_overall) - (original_overall or 0)) >= 0.5
    # RFP: the AI score is the evaluation. A missing QACC baseline is not a discrepancy.
    no_baseline = all(
        (qacc_norm.get(p["id"]) or {}).get("missing")
        for p in template["parameters"]
        if not p.get("allow_na")
    )

    if no_baseline:
        for cmp in comparisons:
            cmp["discrepancy"] = False
            cmp["agreement"] = True
        discrepant = []
        proposed = ai_overall
        score_impact = False
        original_overall = None
        classification = "pending_review" if needs_review else "evaluation_completed"
    elif needs_review:
        classification = "pending_review"
    elif not discrepant:
        classification = "no_discrepancy"
        proposed = original_overall
    elif score_impact:
        classification = "discrepancy_score_impact"
    else:
        classification = "discrepancy_no_score_impact"
        proposed = original_overall

    return {
        "schema": "qace_reevaluation_v1",
        "call_id": call_id,
        "officer_id": officer_id,
        "officer_name": (officer_name or "").strip() or None,
        "call_category": template["category"],
        "call_category_label": template["label"],
        "criteria_version": template["version"],
        "parameters": template["parameters"],
        "qacc": {
            "overall": _round(original_overall),
            "parameter_scores": qacc_norm,
            "derived_overall": _round(qacc_calc),
        },
        "ai": {
            "overall": _round(ai_overall),
            "parameter_scores": ai_params,
            "summary": str((ai_raw or {}).get("summary") or "").strip(),
        },
        "comparisons": comparisons,
        "discrepancies": discrepant,
        "proposed_revised_score": _round(proposed),
        "score_impact": bool(discrepant and score_impact),
        "classification": classification,
        "classification_label": CLASSIFICATIONS[classification],
        "review_status": "pending_review" if classification == "pending_review" else "proposed",
        "confirmed_score": None,
        "review": None,
        "provisional": True,
        "score_cache": score_cache,
        "score_cache_key": score_cache_key,
        "insights": extract_call_insights(corrector, dialogue, force=force_score),
    }


def apply_review(
    result: dict[str, Any],
    *,
    decision: str,
    reviewer: str | None = None,
    reason: str | None = None,
    corrected_score: float | None = None,
) -> dict[str, Any]:
    """FR-09: confirm / reject / correct AI findings."""
    out = dict(result)
    decision = (decision or "").strip().lower()
    if decision not in {"confirm", "reject", "correct"}:
        raise ValueError("decision must be confirm|reject|correct")

    original = (out.get("qacc") or {}).get("overall")
    proposed = out.get("proposed_revised_score")
    if decision == "confirm":
        final = proposed if proposed is not None else original
        review_status = "confirmed"
    elif decision == "reject":
        final = original
        review_status = "rejected"
    else:
        if corrected_score is None:
            raise ValueError("corrected_score required for decision=correct")
        final = float(corrected_score)
        review_status = "corrected"

    out["review"] = {
        "decision": decision,
        "reviewer": reviewer or "qace_reviewer",
        "reason": (reason or "").strip(),
        "at": _now_iso(),
    }
    out["confirmed_score"] = _round(final)
    out["review_status"] = review_status
    out["provisional"] = False
    out["classification"] = "evaluation_completed"
    out["classification_label"] = CLASSIFICATIONS["evaluation_completed"]
    return out


def validate_intake(
    *,
    has_audio: bool,
    call_category: str,
    qacc_scores: dict[str, Any] | None,
    qacc_overall: float | None,
) -> list[str]:
    """FR-02: return list of blocking exception reasons (empty = eligible)."""
    errors: list[str] = []
    if not has_audio:
        errors.append("Recording unavailable")
    try:
        get_template(call_category)
    except KeyError:
        errors.append("Applicable scoring criteria are unavailable")
    return errors


INSIGHTS_PROMPT_VERSION = "v3-crux-mood"
_SENTIMENTS = {"pleasant", "neutral", "unpleasant"}
_YES_NO = {"yes", "no", "unclear"}


def _empty_insights() -> dict[str, Any]:
    return {
        "key_points": [],
        "sentiment": "neutral",
        "keywords": [],
        "call_nature": "",
        "product": "",
        "coaching": "",
        "csat": "unclear",
        "fcr": "unclear",
        "repeat_caller": "unclear",
        "script_adherence": "",
        "script_note": "",
        "issue": "",
        "request": "",
        "commitment": "",
        "next_step": "",
        "sentiment_path": [],
        "mood_drop": False,
        "mood_drop_at": "",
    }


_MOOD_RANK = {"pleasant": 2, "neutral": 1, "unpleasant": 0}
_CLOCK_RE = re.compile(r"^\d{1,2}:\d{2}(?:\.\d+)?$")


def _clip_field(value: Any, limit: int = 300) -> str:
    return str(value or "").strip()[:limit]


def _sentiment_path(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    out: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        sentiment = str(item.get("sentiment") or "").strip().lower()
        at = str(item.get("at") or "").strip()
        if sentiment not in _SENTIMENTS or not _CLOCK_RE.fullmatch(at):
            continue
        out.append({"at": at, "sentiment": sentiment})
        if len(out) >= 6:
            break
    return out


def _mood_drop_at(path: list[dict[str, str]]) -> str:
    previous: int | None = None
    for item in path:
        rank = _MOOD_RANK[item["sentiment"]]
        if previous is not None and rank < previous:
            return item["at"]
        previous = rank
    return ""


def _as_str_list(value: Any, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def _script_text() -> str:
    path = Path(__file__).resolve().parents[1] / "config" / "script.json"
    if not path.is_file():
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("text") or "").strip()


def extract_call_insights(
    corrector: TranscriptCorrector,
    dialogue: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Post-call RFP notes: crux, sentiment, keywords, coaching. Never fails the score."""
    empty = _empty_insights()
    text = (dialogue or "").strip()
    if not text:
        return empty
    script = _script_text()
    raw_key = f"{INSIGHTS_PROMPT_VERSION}|{corrector.model}|{script}|{text}"
    key = "insights-" + hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:24]
    path = SCORE_CACHE_DIR / f"{key}.json"
    if not force and path.is_file():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("schema") == "qoc_insights_v1":
                return {k: cached.get(k, empty[k]) for k in empty}
        except (OSError, ValueError):
            pass

    system = (
        "You review a Pakistani bank contact-centre call. The transcript is Urdu. "
        "Respond in English. Return ONLY JSON with this shape:\n"
        "{\n"
        '  "issue": "the customer problem, or empty",\n'
        '  "request": "what the customer asked for, or empty",\n'
        '  "commitment": "what the agent promised, or empty",\n'
        '  "next_step": "the next step agreed on the call, or empty",\n'
        '  "key_points": ["customer issue", "customer request", "agent commitment", "next step"],\n'
        '  "sentiment": "pleasant|neutral|unpleasant",\n'
        '  "sentiment_path": [{"at": "mm:ss", "sentiment": "pleasant|neutral|unpleasant"}],\n'
        '  "keywords": ["short phrases actually supported by the call"],\n'
        '  "call_nature": "one short label for why the customer called",\n'
        '  "product": "debit card|credit card|loan|account|other|unclear",\n'
        '  "coaching": "one or two sentences on what the agent did well and what to improve",\n'
        '  "csat": "high|neutral|low|unclear",\n'
        '  "fcr": "yes|no|unclear",\n'
        '  "repeat_caller": "yes|no|unclear",\n'
        '  "script_adherence": "followed|partial|missed|not_set",\n'
        '  "script_note": "one sentence on the approved script, or empty"\n'
        "}\n"
        "Use unclear or omit a point when the call does not support it. Do not invent card numbers.\n"
        "sentiment_path is in time order and has at most 6 points. Include the opening mood and the closing mood when the transcript supports them. Use mm:ss from the transcript headers. Leave the path empty when the mood is not supported.\n"
        "script_adherence is not_set when no approved script is provided. Otherwise judge only that script."
    )
    if script:
        system += f"\n\nApproved script:\n{script[:4000]}"
    try:
        raw = _chat_score_raw(
            corrector,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": text[:12000]},
            ],
            groq=_is_groq_corrector(corrector),
        )
    except Exception as exc:
        print(f"[warn] call insights failed: {exc}")
        return empty
    parsed = _parse_json_obj(raw or "") or {}
    sentiment = str(parsed.get("sentiment") or "").strip().lower()
    if sentiment not in _SENTIMENTS:
        sentiment = "neutral"
    csat = str(parsed.get("csat") or "").strip().lower()
    if csat not in {"high", "neutral", "low", "unclear"}:
        csat = "unclear"
    fcr = str(parsed.get("fcr") or "").strip().lower()
    repeat = str(parsed.get("repeat_caller") or "").strip().lower()
    issue = _clip_field(parsed.get("issue"))
    request = _clip_field(parsed.get("request"))
    commitment = _clip_field(parsed.get("commitment"))
    next_step = _clip_field(parsed.get("next_step"))
    mood_path = _sentiment_path(parsed.get("sentiment_path"))
    dropped_at = _mood_drop_at(mood_path)
    points = _as_str_list(parsed.get("key_points"), 6)
    if not points:
        points = [item for item in (issue, request, commitment, next_step) if item]
    insights = {
        "key_points": points,
        "issue": issue,
        "request": request,
        "commitment": commitment,
        "next_step": next_step,
        "sentiment": sentiment,
        "sentiment_path": mood_path,
        "mood_drop": bool(dropped_at),
        "mood_drop_at": dropped_at,
        "keywords": _as_str_list(parsed.get("keywords"), 8),
        "call_nature": str(parsed.get("call_nature") or "").strip()[:120],
        "product": str(parsed.get("product") or "").strip()[:80],
        "coaching": str(parsed.get("coaching") or "").strip()[:500],
        "csat": csat,
        "fcr": fcr if fcr in _YES_NO else "unclear",
        "repeat_caller": repeat if repeat in _YES_NO else "unclear",
        "script_adherence": (
            str(parsed.get("script_adherence") or "").strip().lower()
            if str(parsed.get("script_adherence") or "").strip().lower()
            in {"followed", "partial", "missed", "not_set"}
            else ("not_set" if not script else "partial")
        ),
        "script_note": str(parsed.get("script_note") or "").strip()[:400],
    }
    try:
        path.write_text(
            json.dumps({"schema": "qoc_insights_v1", **insights}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
    return insights


# --- LLM scoring -------------------------------------------------------------

def _score_cache_key(dialogue: str, template: dict[str, Any], model: str) -> str:
    backend = (os.getenv("LLM_BACKEND") or "ollama").strip().lower()
    pii = "off" if backend == "ollama" else ("on" if os.getenv("PII_MASKING", "true").lower() in {"1", "true", "yes", "on"} else "off")
    raw = (
        f"{SCORING_PROMPT_VERSION}|{template.get('version')}|{template.get('category')}"
        f"|{model}|backend={backend}|pii={pii}|{dialogue}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _load_score_cache(key: str) -> dict[str, Any] | None:
    path = SCORE_CACHE_DIR / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("parameters"), list):
        return None
    return data


def _save_score_cache(key: str, payload: dict[str, Any], *, model: str) -> None:
    path = SCORE_CACHE_DIR / f"{key}.json"
    out = {
        "schema": "qoc_score_cache_v1",
        "prompt_version": SCORING_PROMPT_VERSION,
        "model": model,
        "parameters": payload.get("parameters") or [],
        "summary": payload.get("summary") or "",
    }
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def _is_groq_corrector(corrector: TranscriptCorrector) -> bool:
    base = (getattr(corrector, "api_base", None) or "").lower()
    return "groq.com" in base


_TURN_HEAD_RE = re.compile(
    r"^(Agent|Customer) \[(\d+):(\d+(?:\.\d+)?)"
)
_MONTH_NAME_RE = (
    r"جنوری|فروری|مارچ|اپریل|مئی|جون|جولائی|اگست|ستمبر|اکتوبر|نومبر|نویمبر|دسمبر|"
    r"january|february|march|april|may|june|july|august|september|october|november|december"
)
_CALENDAR_DATE_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})\s+(?:{_MONTH_NAME_RE})\s+((?:19|20)\d{{2}})",
    re.IGNORECASE,
)
_SPOKEN_DIGIT_RE = re.compile(
    r"(?:صفر|ایک|دو|تین|چار|پانچ|چھ|سات|آٹھ|نو|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|"
    r"زیرو|ون|ٹو|تھری|فور|فائیو|سکس|سیون|ایٹ|نائن)",
    re.IGNORECASE,
)


def _dialogue_turns(dialogue: str) -> list[tuple[str, float, str]]:
    turns: list[tuple[str, float, str]] = []
    for block in (dialogue or "").split("\n\n"):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        match = _TURN_HEAD_RE.match(lines[0].strip())
        if not match:
            continue
        start = int(match.group(2)) * 60 + float(match.group(3))
        turns.append((match.group(1), start, " ".join(lines[1:])))
    return turns


def _digit_tokens(text: str) -> int:
    return len(re.findall(r"\d", text or "")) + len(_SPOKEN_DIGIT_RE.findall(text or ""))


def _verification_facts(dialogue: str) -> str:
    """Neutral facts so a split number or a calendar date is not missed.

    These are observations about any transcript. They do not assign a score.
    """
    turns = _dialogue_turns(dialogue)
    customer = [(start, text) for speaker, start, text in turns if speaker == "Customer"]
    longest = 0
    for index, (start, _) in enumerate(customer):
        total = 0
        for later, text in customer[index:]:
            if later - start > 40:
                break
            total += _digit_tokens(text)
        longest = max(longest, total)
    facts: list[str] = []
    if longest >= 12:
        facts.append(
            "Customer turns include a long number spoken in pieces "
            f"({longest} digit-sized tokens within 40 seconds). "
            "Do not treat that number as missing because it is split across turns."
        )
    if any(
        speaker == "Customer" and _CALENDAR_DATE_RE.search(text)
        for speaker, _, text in turns
    ):
        facts.append(
            "A customer turn states a calendar date as a day, a month name, and a year. "
            "Treat that as a date of birth when it follows an agent question, "
            "even if that question does not spell the words date of birth."
        )
    if not facts:
        return ""
    return "Transcript facts (derived, not a score):\n- " + "\n- ".join(facts) + "\n\n"


def _param_lines(params: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for p in params:
        na = " (may be not_applicable)" if p.get("allow_na") else ""
        lines.append(
            f'- id="{p["id"]}" name="{p["name"]}" max_points={p["max_points"]}{na}\n'
            f'  rule: {p["rule"]}'
        )
    return lines


def _scoring_system_prompt(
    template: dict[str, Any],
    *,
    compact: bool,
    want_summary: bool,
) -> str:
    """Shared rubrics; compact mode keeps JSON short enough for Groq's ~900 cap."""
    if compact:
        field_rules = """For each parameter set (keep strings SHORT — evidence ≤12 words, explanation ≤15 words):
- outcome: compliant | partial | non_compliant | not_applicable | uncertain
- score: number from 0 to max_points (0 if non_compliant; max if compliant; round(max/2) if partial; null if not_applicable/uncertain)
- confidence: 0.0-1.0
- evidence: brief Agent quote/paraphrase (or "")
- timestamp: mm:ss or ""
- explanation: one short clause"""
        summary_rule = (
            '- Include "summary": one short sentence.\n'
            if want_summary
            else '- Omit "summary" (or use "").\n'
        )
        shape = """JSON shape:
{{
  "summary": "..." ,
  "parameters": [
    {{"id":"verification_kyc","outcome":"compliant","score":15,"confidence":0.9,"evidence":"...","timestamp":"00:34","explanation":"..."}}
  ]
}}
Score ONLY the parameters listed in the user message. Return every listed id exactly once."""
    else:
        field_rules = """For each parameter set:
- outcome: compliant | partial | non_compliant | not_applicable | uncertain
- score: number from 0 to max_points (0 if non_compliant; max if compliant; round(max/2) if partial; null if not_applicable/uncertain)
- confidence: 0.0-1.0
- evidence: short quote or paraphrase from the call
- timestamp: mm:ss if known from transcript headers, else ""
- explanation: why this outcome vs the rule"""
        summary_rule = ""
        shape = """JSON shape:
{{
  "summary": "2-3 sentences",
  "parameters": [
    {{
      "id": "verification_kyc",
      "outcome": "compliant",
      "score": 15,
      "confidence": 0.9,
      "evidence": "...",
      "timestamp": "00:34",
      "explanation": "..."
    }}
  ]
}}"""

    return f"""You are a QACE secondary call-quality evaluator for a Pakistani bank.
Evaluate the transcript ONLY against the approved parameters below (version {template["version"]}, category {template["label"]}).
Do not invent new parameters. Respond in English. Return ONLY JSON.
Be consistent: the same evidence must always map to the same outcome/score.

{field_rules}
{summary_rule}
Decision rubrics (apply strictly; do not invent middle grades beyond these):
- Prefer compliant when the required behavior is clearly present, even if imperfect wording.
- Use partial ONLY when a required element is clearly missing or the agent is clearly impatient/dismissive.
- Use non_compliant when the required behavior is absent or harmful.
- If evidence is weak/ambiguous, use outcome=uncertain and low confidence — do not guess.

ASR / evidence limits (critical — do not punish transcript noise as agent failure):
- Customer turns may be phone-channel ASR soup, digit-name fragments, or [unclear].
  That is an evidence limit, NOT proof the agent failed KYC, listening, empathy, or process.
- Score Agent behavior from clear Agent speech and dialogue structure (questions asked,
  process steps stated, courtesy phrases), not from whether Customer ASR is coherent.
- verification_kyc: compliant when the agent asks for identity details and the customer
  supplies them. The ask is often garbled, so the words CNIC, card, account, or date of
  birth may not be spelled correctly. Judge from the exchange, not from those spellings.
  A long number split across consecutive customer turns is one identifier. A day, a
  month name, and a year on a customer turn is a date. When both appear after the agent
  asks, do not say there is no evidence of a CNIC or date of birth, and do not relabel
  the number as a different field. Use partial only when a required identity field was
  neither asked nor supplied. Do not describe an agent line as acknowledging a name
  unless that line contains the name. Thanks or goodbye is not name acknowledgement.
  Use uncertain only when you cannot tell whether the agent attempted verification.
- For non_compliant / partial on any parameter, evidence must quote clear Agent speech
  (or a clear harmful action). Do not cite incoherent Customer ASR as the sole reason.
- Prefer uncertain (low confidence) over zeroing a parameter when the transcript is too
  damaged to judge fairly.

Hold / transfer (allow_na) — decide firmly; avoid uncertain when evidence is clear:
- not_applicable when the transcript has NO hold, wait-on-line, queue/check-please, or transfer
  (do NOT use uncertain just because the call is short or Customer ASR is noisy).
- If hold/wait/transfer/line-please appears (Urdu/English: ہول، ہولڈ، wait، ویٹ، hold،
  transfer، لائن پر رہیے، کال پر ویٹ، انتظار فرمائیں، چیک کیے جا رہے), the parameter APPLIES.
- compliant = courtesy hold with permission OR reason OR callback/wait intent.
  Prefer compliant when any clear courtesy wait/hold phrase is present.
- partial = hold/transfer used with no courtesy/permission/reason at all.
- non_compliant = abrupt hang-up/transfer with no courtesy.
- uncertain ONLY if you cannot tell whether a hold/transfer occurred at all.

active_listening: compliant if agent acknowledges/clarifies the issue at least once; partial only if agent repeatedly ignores or talks over the customer.
empathy_tone: compliant if overall courteous; partial only for clear impatience/rudeness (one firm redirect alone is NOT enough for partial).
call_closure: compliant if polite thanks/goodbye or feedback invite; partial only if the call ends abruptly with no closing courtesy. If the final Agent turn is ASR garbage / [unclear] but an earlier clear thanks/goodbye exists, prefer compliant or uncertain — do not non_compliant solely on a mangled last line.
accuracy_information / process_adherence: judge from clear Agent statements of process/timeline/policy; do not mark uncertain or zero solely because nearby Customer ASR is incoherent or a later line is [unclear]. If the Agent clearly stated a process/result (card timeline, balance, redirect to BISP office, etc.), prefer compliant/partial over uncertain.

{shape}
"""


def _chat_score_raw(
    corrector: TranscriptCorrector,
    messages: list[dict[str, str]],
    *,
    groq: bool,
) -> str:
    prev = corrector.max_output_tokens
    if groq:
        corrector.max_output_tokens = min(prev, _GROQ_MAX_OUT)
    else:
        corrector.max_output_tokens = max(prev, 4500)
    try:
        if corrector.backend == "ollama":
            return corrector._chat_ollama(messages)
        return corrector._chat_openai(messages)
    finally:
        corrector.max_output_tokens = prev


def _score_param_chunk(
    corrector: TranscriptCorrector,
    dialogue: str,
    template: dict[str, Any],
    params: list[dict[str, Any]],
    *,
    groq: bool,
    compact: bool,
    want_summary: bool,
) -> dict[str, Any] | None:
    system = _scoring_system_prompt(template, compact=compact, want_summary=want_summary)
    user = (
        "Approved parameters (score ONLY these):\n"
        + "\n".join(_param_lines(params))
        + "\n\n"
        + _verification_facts(dialogue)
        + "Transcript:\n"
        + dialogue
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        raw = _chat_score_raw(corrector, messages, groq=groq)
    except Exception as exc:
        print(f"[warn] score chunk failed: {exc}")
        return None
    return _parse_json_obj(raw)


def _score_with_llm(
    corrector: TranscriptCorrector,
    dialogue: str,
    template: dict[str, Any],
    *,
    force_score: bool = False,
) -> tuple[dict[str, Any] | None, str, str]:
    cache_key = _score_cache_key(dialogue, template, corrector.model)
    if not force_score:
        cached = _load_score_cache(cache_key)
        if cached is not None:
            return {
                "summary": cached.get("summary") or "",
                "parameters": cached.get("parameters") or [],
            }, "hit", cache_key

    groq = _is_groq_corrector(corrector)
    all_params = list(template.get("parameters") or [])
    merged_params: list[Any] = []
    summary = ""

    if groq:
        # One full 9-param JSON exceeds Groq's ~900 completion cap → empty scores.
        # Score small chunks and merge (Ollama/OpenRouter stay single-shot below).
        for i in range(0, len(all_params), _GROQ_PARAM_CHUNK):
            chunk = all_params[i : i + _GROQ_PARAM_CHUNK]
            parsed = _score_param_chunk(
                corrector,
                dialogue,
                template,
                chunk,
                groq=True,
                compact=True,
                want_summary=(i == 0),
            )
            if not isinstance(parsed, dict):
                continue
            if i == 0:
                summary = str(parsed.get("summary") or "")
            items = parsed.get("parameters")
            if isinstance(items, list):
                merged_params.extend(items)
        parsed_out: dict[str, Any] | None = (
            {"summary": summary, "parameters": merged_params} if merged_params else None
        )
    else:
        parsed_out = _score_param_chunk(
            corrector,
            dialogue,
            template,
            all_params,
            groq=False,
            compact=False,
            want_summary=True,
        )

    if isinstance(parsed_out, dict) and isinstance(parsed_out.get("parameters"), list):
        try:
            _save_score_cache(cache_key, parsed_out, model=corrector.model)
        except OSError:
            pass
    return parsed_out, "miss", cache_key


# --- normalize / compare / score ---------------------------------------------

def _normalize_ai_parameters(
    raw: dict[str, Any] | None, template: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    items = (raw or {}).get("parameters") if isinstance(raw, dict) else None
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id") or "").strip()
            if not pid:
                continue
            by_id[pid] = item

    out: dict[str, dict[str, Any]] = {}
    for p in template["parameters"]:
        pid = p["id"]
        item = by_id.get(pid) or {}
        outcome = str(item.get("outcome") or "uncertain").strip().lower()
        if outcome not in OUTCOMES:
            outcome = "uncertain"
        if outcome == "not_applicable" and not p.get("allow_na"):
            outcome = "uncertain"
        score = _coerce_score(item.get("score"), p["max_points"], outcome)
        conf = item.get("confidence")
        try:
            confidence = max(0.0, min(1.0, float(conf)))
        except (TypeError, ValueError):
            confidence = 0.4 if outcome == "uncertain" else 0.7
        out[pid] = {
            "id": pid,
            "name": p["name"],
            "max_points": p["max_points"],
            "rule": p["rule"],
            "outcome": outcome,
            "score": score,
            "confidence": round(confidence, 3),
            "evidence": str(item.get("evidence") or "").strip(),
            "timestamp": str(item.get("timestamp") or "").strip(),
            "explanation": str(item.get("explanation") or "").strip(),
        }
    return out


def _normalize_qacc_scores(
    qacc_scores: dict[str, Any], template: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Accept {param_id: number|{score,outcome}} maps.

    Blank / omitted values on allow_na parameters are treated as not_applicable
    (BRD FR-04), not as a missing baseline that skips comparison.
    """
    raw = qacc_scores or {}
    out: dict[str, dict[str, Any]] = {}
    for p in template["parameters"]:
        pid = p["id"]
        val = raw.get(pid)
        allow_na = bool(p.get("allow_na"))

        # Omitted key or explicit null/empty
        if val is None or val == "" or (isinstance(val, dict) and val.get("score") is None and not str(val.get("outcome") or "").strip()):
            if allow_na:
                out[pid] = {
                    "id": pid,
                    "name": p["name"],
                    "max_points": p["max_points"],
                    "rule": p["rule"],
                    "outcome": "not_applicable",
                    "score": None,
                    "missing": False,
                }
                continue
            out[pid] = _blank_qacc(p)
            out[pid]["missing"] = True
            continue

        if isinstance(val, dict):
            outcome = str(val.get("outcome") or "").strip().lower()
            score = val.get("score")
        else:
            outcome = ""
            score = val
        # Explicit NA markers from intake
        if isinstance(val, str) and val.strip().lower() in {"na", "n/a", "not_applicable"}:
            outcome = "not_applicable"
            score = None
        try:
            score_f = float(score) if score is not None and score != "" else None
        except (TypeError, ValueError):
            score_f = None
        if not outcome:
            if score_f is None and allow_na:
                outcome = "not_applicable"
            elif score_f is None:
                outcome = "uncertain"
            elif score_f >= p["max_points"] - 1e-6:
                outcome = "compliant"
            elif score_f <= 0:
                outcome = "non_compliant"
            else:
                outcome = "partial"
        if outcome not in OUTCOMES:
            outcome = "partial"
        if outcome == "not_applicable" and not allow_na:
            outcome = "uncertain"
        out[pid] = {
            "id": pid,
            "name": p["name"],
            "max_points": p["max_points"],
            "rule": p["rule"],
            "outcome": outcome,
            "score": _coerce_score(score_f, p["max_points"], outcome),
            "missing": False,
        }
    return out


def _compare_parameter(
    param: dict[str, Any], qacc: dict[str, Any], ai: dict[str, Any]
) -> dict[str, Any]:
    q_score = qacc.get("score")
    a_score = ai.get("score")
    q_out = qacc.get("outcome")
    a_out = ai.get("outcome")
    q_missing = bool(qacc.get("missing"))

    # No QACC baseline for required params → intake gap, not a scored discrepancy
    if q_missing:
        discrepancy = False
    elif q_out == "not_applicable" and a_out == "not_applicable":
        discrepancy = False
    elif q_out == "not_applicable" or a_out == "not_applicable":
        # One side N/A and the other scored (or uncertain) → real disagreement
        discrepancy = True
    elif a_out == "uncertain":
        # Surface for review queue without claiming QACC was wrong
        discrepancy = True
    elif q_score is None or a_score is None:
        discrepancy = q_out != a_out
    else:
        discrepancy = abs(float(q_score) - float(a_score)) >= 0.5 or (
            q_out != a_out and not (q_out == "compliant" and a_out == "compliant")
        )

    delta = None
    if q_score is not None and a_score is not None:
        delta = round(float(a_score) - float(q_score), 2)

    return {
        "id": param["id"],
        "name": param["name"],
        "max_points": param["max_points"],
        "rule": param["rule"],
        "qacc_score": q_score,
        "qacc_outcome": q_out,
        "qacc_missing": q_missing,
        "ai_score": a_score,
        "ai_outcome": a_out,
        "ai_confidence": ai.get("confidence"),
        "discrepancy": bool(discrepancy),
        "score_delta": delta,
        "evidence": ai.get("evidence") or "",
        "timestamp": ai.get("timestamp") or "",
        "explanation": ai.get("explanation") or "",
        "agreement": not discrepancy,
    }


def _proposed_revised_score(
    comparisons: list[dict[str, Any]], template: dict[str, Any]
) -> float | None:
    """Use AI scores where confident; keep QACC where AI uncertain."""
    rows = []
    for p in template["parameters"]:
        cmp = next((c for c in comparisons if c["id"] == p["id"]), None)
        if not cmp:
            continue
        if cmp.get("ai_outcome") == "uncertain" or (
            cmp.get("ai_confidence") is not None
            and float(cmp["ai_confidence"]) < CONFIDENCE_REVIEW_THRESHOLD
        ):
            score = cmp.get("qacc_score")
            outcome = cmp.get("qacc_outcome")
        else:
            score = cmp.get("ai_score")
            outcome = cmp.get("ai_outcome")
        rows.append(
            {"max_points": p["max_points"], "score": score, "outcome": outcome}
        )
    return _overall_from_params(rows)


def _overall_from_params(rows: list[dict[str, Any]]) -> float | None:
    earned = 0.0
    possible = 0.0
    for r in rows:
        outcome = r.get("outcome")
        if outcome == "not_applicable":
            continue
        max_p = float(r.get("max_points") or 0)
        if max_p <= 0:
            continue
        possible += max_p
        sc = r.get("score")
        if sc is None:
            if outcome == "compliant":
                earned += max_p
            elif outcome == "partial":
                earned += max_p * 0.5
            # non_compliant / uncertain → 0
        else:
            earned += max(0.0, min(max_p, float(sc)))
    if possible <= 0:
        return None
    return round(100.0 * earned / possible, 1)


def _coerce_score(score: Any, max_points: float, outcome: str) -> float | None:
    if outcome == "not_applicable":
        return None
    if outcome == "uncertain" and score is None:
        return None
    if score is None:
        if outcome == "compliant":
            return float(max_points)
        if outcome == "partial":
            return round(float(max_points) * 0.5, 2)
        if outcome == "non_compliant":
            return 0.0
        return None
    try:
        return round(max(0.0, min(float(max_points), float(score))), 2)
    except (TypeError, ValueError):
        return None


def _blank_ai(param: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": param["id"],
        "name": param["name"],
        "max_points": param["max_points"],
        "rule": param["rule"],
        "outcome": "uncertain",
        "score": None,
        "confidence": 0.0,
        "evidence": "",
        "timestamp": "",
        "explanation": "AI did not return this parameter",
    }


def _blank_qacc(param: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": param["id"],
        "name": param["name"],
        "max_points": param["max_points"],
        "rule": param["rule"],
        "outcome": "uncertain",
        "score": None,
        "missing": True,
    }


def _unable(
    template: dict[str, Any],
    *,
    reason: str,
    call_id: str | None,
    officer_id: str | None,
    qacc_scores: dict[str, Any],
    qacc_overall: float | None,
    officer_name: str | None = None,
) -> dict[str, Any]:
    return {
        "schema": "qace_reevaluation_v1",
        "call_id": call_id,
        "officer_id": officer_id,
        "officer_name": (officer_name or "").strip() or None,
        "call_category": template["category"],
        "call_category_label": template["label"],
        "criteria_version": template["version"],
        "parameters": template["parameters"],
        "qacc": {
            "overall": _round(qacc_overall),
            "parameter_scores": _normalize_qacc_scores(qacc_scores or {}, template),
        },
        "ai": {"overall": None, "parameter_scores": {}, "summary": ""},
        "comparisons": [],
        "discrepancies": [],
        "proposed_revised_score": None,
        "score_impact": False,
        "classification": "unable_to_evaluate",
        "classification_label": CLASSIFICATIONS["unable_to_evaluate"],
        "exception_reason": reason,
        "review_status": "unable_to_evaluate",
        "confirmed_score": None,
        "review": None,
        "provisional": True,
    }


def _extract_json_objects(blob: str) -> list[dict[str, Any]]:
    """Pull complete {...} objects from a (possibly truncated) JSON array blob."""
    out: list[dict[str, Any]] = []
    i = 0
    n = len(blob)
    while i < n:
        if blob[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        j = i
        while j < n:
            ch = blob[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        chunk = blob[i : j + 1]
                        try:
                            obj = json.loads(chunk)
                        except ValueError:
                            obj = None
                        if isinstance(obj, dict):
                            out.append(obj)
                        i = j + 1
                        break
            j += 1
        else:
            break
    return out


def _parse_json_obj(raw: str) -> dict[str, Any] | None:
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
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    # Truncated completions (common under Groq max_tokens): salvage finished param objects.
    m = re.search(r'"parameters"\s*:\s*\[', text)
    if not m:
        return None
    objs = _extract_json_objects(text[m.end() :])
    if not objs:
        return None
    summary = ""
    sm = re.search(r'"summary"\s*:\s*"((?:\\.|[^"\\])*)"', text)
    if sm:
        try:
            summary = json.loads(f'"{sm.group(1)}"')
        except ValueError:
            summary = sm.group(1)
    return {"summary": summary, "parameters": objs}


def _round(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return round(float(v), 1)
    except (TypeError, ValueError):
        return None


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()
