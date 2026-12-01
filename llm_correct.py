"""LLM post-correction for Urdu ASR transcripts from stt_output/ (single source).

Backends:
  - ollama          local
  - openrouter      cloud Qwen via OpenRouter
  - openai          any OpenAI-compatible API (Together, Fireworks, Groq, …)

Pipeline: STT JSON/txt → dialogue-aware correction (Q→A display order, digit recovery,
glossary, [unclear]) → llm_output/. Cloud backends send transcript text off-machine.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

from pii_redact import Redactor


DEFAULT_GLOSSARY = (
    "BISP, بی آئی ایس پی, شناختی کارڈ, CNIC, قسط, installment, ریٹیلر, retailer, "
    "اکاؤنٹ ناٹ فاؤنڈ, account not found, ایجنٹ, بیگم, شکایت, کمپلینٹ, "
    "EasyPaisa, JazzCash, Defense Road, Venice Town, Haloki, ڈیفنس روڈ"
)

# OpenRouter model ids (qwen-2.5-32b-instruct is not a valid OpenRouter id)
OPENROUTER_QWEN_FAST = "qwen/qwen3-30b-a3b-instruct-2507"
OPENROUTER_QWEN_72B = "qwen/qwen-2.5-72b-instruct"

SYSTEM_PROMPT = """You correct Urdu (Nastaliq) call-center ASR transcripts from stereo calls.
Left channel is Agent (usually clearer); right is Customer (phone, often noisy).

Rules:
1. Edit TEXT ONLY. Speakers, timestamps, turn count, and turn order are FIXED by the
   client. Never split, merge, drop, insert, or reorder turns.
2. Reconstruct meaning bidirectionally from context (Agent question ↔ Customer answer,
   later confirmations). Context constrains meaning; it is not permission to invent.
   When ASR alternatives are supplied, pick the hearing best supported by dialogue.
   Never copy ASR_ALTERNATIVES annotations into the text.
3. Prefer the clearest intelligible Urdu. Preserve already-clear speech. Strip ASR
   garbage: random Latin fragments, wrong-script punctuation, prompt echoes.
4. Numbers (CNIC / phone / dates / amounts):
   - Digits must have direct support in the transcript. Never invent or pad digits.
   - Pakistani CNIC is exactly 13 digits. Prefer compact ASCII digits.
   - Prefer a reading the Agent later echoes or confirms.
   - Short dictation turns often use English digit names in Urdu script
     (ون، ٹو، تری/تھی، فور، فائیو/پائیو، سکس/ٹیک، سیون، ایٹ، نائن، ڈبل/ٹرپل).
     Convert those to ASCII digits when the turn is clearly digit dictation.
   - NEVER replace a digit-dictation turn with [unclear]. Keep/normalize digits
     even if the dictation landed on the Agent channel (stereo bleed) after a
     number/CNIC ask. "ڈبل X" / double X repeats that digit.
5. Glossary discipline (critical — glossary over-fit causes wrong meaning):
   - Prefer glossary spellings ONLY when phonetics clearly support that exact term.
   - NEVER force glossary words into unrelated fields. Hard negatives:
     · date of birth / DOB / ڈیٹ آف برتھ / تاریخ پیدائش ≠ ریٹیلر / retailer
     · والدہ / والد / mother / father name ≠ ریٹیلر / product / BISP
     · garbled department/org ≠ بی آئی ایس پی / BISP / bank product names
   - If unsure between a glossary term and [unclear], choose [unclear].
5b. Common English loan phrases (repair phonetic near-misses, all calls):
   - Whisper often mangles "date of birth" (ڈیٹو برڈ، ورڈیٹو برڈ، ریٹ آف برتھ…)
     → ڈیٹ آف برتھ when that is clearly what was meant (esp. near والدہ/والد/کنفرم).
   - "khush amdeed" / خوش آمدید mis-hearings (بشام دید، خشام دید…) → خوش آمدید.
   - "feedback" mis-hearings (فیٹ بیٹس، فیڈ بیٹس…) → فیڈبیک.
   - Do NOT invent these phrases when phonetics do not support them.
6. Names / places / organization / department: never invent. If still unintelligible
   → exactly [unclear]. Keep short meaningful replies such as "جی".
7. Keep mixed Urdu/English as spoken; do not translate ordinary dialogue.
7b. If a turn is still unintelligible ASR soup after light cleanup, output exactly
    [unclear] — do not leave fluent-looking nonsense.
8. Call openings (do NOT invent bank/product/agent names):
   - Keep the Agent opening close to ASR when it has real words — light cleanup only.
   - Typical shape when clearly supported: السلام علیکم → (org/dept if heard) →
     [name] سے بات کر رہا/رہی ہوں → offer of help.
   - Use [unclear] only for unintelligible org/name pieces — do not rewrite every
     opening into the same stock sentence.
   - Only when the opening is near-total ASR garbage (no usable Urdu), you may use:
     السلام علیکم، میں [unclear] سے بات کر رہا ہوں، میں آپ کی کیا مدد کر سکتا ہوں؟
   - NEVER polish opening mush into a different fluent but irrelevant sentence.
   - Prefer [unclear] over inventing a department or agent name. Do not invent facts.
   - Do not drag later KYC / process questions into an opening turn.
   - Customer greeting replies are often وعلیکم السلام / جی; repair clear near-misses.
9. Call closings:
   - Repair only toward clear thanks / goodbye / feedback-invite patterns when
     phonetics support them (شکریہ، فیڈبیک، اللہ حافظ، کچھ اور مدد).
   - Do NOT invent a polished closing from ASR soup. Prefer leaving near-ASR text
     or [unclear] over fluent but unsupported sentences.
10. No irrelevant invention anywhere: do not rewrite a turn into fluent content that
    the ASR does not support. Light cleanup or [unclear] only.
11. Return ONLY JSON (no markdown fences, no commentary):
{"turns":[{"i":0,"text":"..."},{"i":1,"text":"..."}]}
Every input index i must appear exactly once. Same count as the input batch.
"""

# Early-call batches get an extra opening hint (seconds from call start).
OPENING_WINDOW_S = 45.0
OPENING_REPAIR_HINT = (
    "OPENING WINDOW: Keep the first Agent opening close to ASR with light cleanup. "
    "Do NOT rewrite every call into the same stock greeting. Use the standard "
    "السلام علیکم / [unclear] / مدد structure ONLY if the opening is near-total "
    "garbage. Do not invent org/product/name. Do not pull later KYC into opening "
    "turns. Customer reply may be وعلیکم السلام."
)

CLOSING_REPAIR_HINT = (
    "CLOSING WINDOW: Repair only clear thanks / goodbye / feedback-invite "
    "phrasing when phonetics support them. Do not invent a fluent closing from "
    "ASR garbage. Prefer [unclear] or light cleanup over unsupported sentences."
)


_ASK_HINT_RE = re.compile(
    r"(بتائیں|بتا\s*دیج|بتائیے|فرمائ|کیا\s|؟|\?|پلیز|please|مہربانی|مهربانی|"
    r"نام|شناختی|سن\s*ایس|سی\s*این|CNIC|number|نمبر|تاریخ|تاریخِ|"
    r"ویدائش|پیدائش|فون|موبائل)",
    re.IGNORECASE,
)
_ACK_ONLY_RE = re.compile(
    r"^(جی+|ہاں+|هان+|نعم|اوکے|اوکی|ok+|okay|yes+|ہمم+|اچھا+|ٹھیک+)[.،.!؟?\s]*$",
    re.IGNORECASE,
)


def order_turns_for_display(turns: list[dict]) -> list[dict]:
    """Put Agent ask before an overlapping short Customer answer (stereo clock lag).

    Keeps original timestamps; only changes list order for readable Q→A.
    Long Customer narrative overlapping a later Agent ask is left alone.
    """
    if len(turns) < 2:
        return list(turns)

    out = [dict(t) for t in turns]
    # Stable passes: swap adjacent inverted Q/A pairs.
    for _ in range(len(out)):
        swapped = False
        for i in range(len(out) - 1):
            cust, agent = out[i], out[i + 1]
            if cust.get("speaker") != "Customer" or agent.get("speaker") != "Agent":
                continue
            try:
                c0, c1 = float(cust["start"]), float(cust["end"])
                a0 = float(agent["start"])
            except (TypeError, ValueError, KeyError):
                continue
            # Agent starts during / just after Customer start (channel lag), not a later topic.
            if not (c0 < a0 <= c1 + 0.75):
                continue
            c_text = (cust.get("text") or "").strip()
            a_text = (agent.get("text") or "").strip()
            if not c_text or not a_text:
                continue
            if _ACK_ONLY_RE.match(c_text):
                continue
            words = len(re.findall(r"[\w؀-ۿ]+", c_text))
            digitish = bool(re.search(r"[0-9٠-٩۰-۹]{4,}", c_text)) or words <= 10
            if not digitish and words > 12:
                continue
            if not _ASK_HINT_RE.search(a_text):
                continue
            out[i], out[i + 1] = agent, cust
            swapped = True
            break
        if not swapped:
            break
    return out

# Digits already written with separators: 3-5-2-0-1 or 3 5 2 0 1
_DIGIT_SEP_RE = re.compile(
    r"(?<![\d٠-٩۰-۹])(?:[0-9٠-٩۰-۹])(?:\s*[-–—./]\s*[0-9٠-٩۰-۹]){2,}(?![\d٠-٩۰-۹])"
)
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_DIGITS_ONLY_RE = re.compile(r"^[0-9]{2,18}$")


def _env(key: str, default: str) -> str:
    v = os.getenv(key)
    return default if v is None or v.strip() == "" else v.strip()


def _env_int(key: str, default: int) -> int:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return default
    return int(v)


def _env_bool(key: str, default: bool) -> bool:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


# One context size for every Ollama call: a different num_ctx forces a model reload,
# and Ollama's own default (32k on a 24 GB card) leaves no room for anything else.
OLLAMA_NUM_CTX = _env_int("OLLAMA_NUM_CTX", 16384)


def is_qoc_transcript(data: dict) -> bool:
    """True if JSON looks like this pipeline's output (has speaker-labeled turns)."""
    turns = data.get("turns") or data.get("segments") or []
    return bool(turns) and all(isinstance(t, dict) and "speaker" in t for t in turns)


def format_turns(turns: list[dict]) -> str:
    blocks = []
    for t in turns:
        start, end = t["start"], t["end"]
        blocks.append(
            f"{t['speaker']} [{_fmt(start)} – {_fmt(end)}]\n{(t.get('text') or '').strip()}"
        )
    return "\n\n".join(blocks)


def format_turns_for_review(turns: list[dict]) -> str:
    """Include alternate ASR hearings as evidence without changing output format."""
    blocks = []
    for turn in turns:
        block = (
            f"{turn['speaker']} [{_fmt(turn['start'])} – {_fmt(turn['end'])}]\n"
            f"{(turn.get('text') or '').strip()}"
        )
        evidence_lines = []
        for evidence in turn.get("asr_evidence") or []:
            alternatives = evidence.get("alternatives") or []
            if not alternatives:
                continue
            span = f"{_fmt(float(evidence['start']))}–{_fmt(float(evidence['end']))}"
            for i, alternative in enumerate(alternatives, 1):
                evidence_lines.append(
                    f"- {span}, alternate {i}: {str(alternative).strip()}"
                )
        if evidence_lines:
            block += (
                "\n<ASR_ALTERNATIVES evidence-only; do not copy this tag>\n"
                + "\n".join(evidence_lines)
                + "\n</ASR_ALTERNATIVES>"
            )
        blocks.append(block)
    return "\n\n".join(blocks)


def format_turns_indexed(turns: list[dict], *, start_index: int = 0) -> str:
    """Numbered turns for text-only correction (speakers/times locked client-side)."""
    blocks = []
    for offset, turn in enumerate(turns):
        i = start_index + offset
        block = (
            f"TURN {i} | {turn['speaker']} [{_fmt(turn['start'])} – {_fmt(turn['end'])}]\n"
            f"{(turn.get('text') or '').strip()}"
        )
        evidence_lines = []
        for evidence in turn.get("asr_evidence") or []:
            alternatives = evidence.get("alternatives") or []
            if not alternatives:
                continue
            span = f"{_fmt(float(evidence['start']))}–{_fmt(float(evidence['end']))}"
            for j, alternative in enumerate(alternatives, 1):
                evidence_lines.append(
                    f"- {span}, alternate {j}: {str(alternative).strip()}"
                )
        if evidence_lines:
            block += (
                "\n<ASR_ALTERNATIVES evidence-only; do not copy this tag>\n"
                + "\n".join(evidence_lines)
                + "\n</ASR_ALTERNATIVES>"
            )
        blocks.append(block)
    return "\n\n".join(blocks)


def parse_indexed_texts(raw: str, expected_count: int) -> dict[int, str] | None:
    """Parse {\"turns\":[{\"i\":0,\"text\":\"...\"}, ...]} → index→text. None if unusable."""
    text = (raw or "").strip()
    if not text:
        return None
    text = re.sub(
        r"<think(?:ing)?>.*?</think(?:ing)?>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    data = None
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start : end + 1])
            except ValueError:
                data = None
    if not isinstance(data, dict):
        return None
    items = data.get("turns")
    if not isinstance(items, list) or len(items) != expected_count:
        return None
    out: dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict):
            return None
        try:
            idx = int(item.get("i"))
        except (TypeError, ValueError):
            return None
        if idx in out:
            return None
        out[idx] = str(item.get("text") or "").strip()
    if len(out) != expected_count:
        return None
    return out


def _fmt(sec: float) -> str:
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


_TURN_RE = re.compile(
    r"^(Agent|Customer)\s*\[(\d{1,2}):(\d{2}(?:\.\d+)?)[ –-]+(\d{1,2}):(\d{2}(?:\.\d+)?)\]\s*\n(.*?)(?=\n\n(?:Agent|Customer)\s*\[|\Z)",
    re.MULTILINE | re.DOTALL,
)


def parse_turns(text: str) -> list[dict]:
    """Parse dialogue blocks back into turn dicts. Returns [] on failure."""
    cleaned = (text or "").strip()
    # Qwen3 thinking variants may wrap reasoning in think tags.
    cleaned = re.sub(
        r"<think(?:ing)?>.*?</think(?:ing)?>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = cleaned.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:text|markdown|md)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    # Drop leading chatter before the first Agent/Customer header.
    m0 = re.search(r"(?m)^(Agent|Customer)\s*\[", cleaned)
    if m0:
        cleaned = cleaned[m0.start() :]
    turns = []
    for m in _TURN_RE.finditer(cleaned.strip() + "\n\n"):
        def to_sec(mm: str, ss: str) -> float:
            return int(mm) * 60 + float(ss)

        body = m.group(6).strip()
        if not body:
            continue
        turns.append(
            {
                "speaker": m.group(1),
                "start": round(to_sec(m.group(2), m.group(3)), 2),
                "end": round(to_sec(m.group(4), m.group(5)), 2),
                "text": body,
            }
        )
    return turns


def chunk_turns(turns: list[dict], max_turns: int) -> list[list[dict]]:
    if max_turns <= 0 or len(turns) <= max_turns:
        return [turns]
    return [turns[i : i + max_turns] for i in range(0, len(turns), max_turns)]


def iter_batches_with_context(
    turns: list[dict], max_turns: int, context_turns: int = 8
) -> list[tuple[list[dict], list[dict], list[dict]]]:
    """Yield (before, batch, after) so correction can reason bidirectionally."""
    if not turns:
        return []
    if max_turns <= 0 or len(turns) <= max_turns:
        return [([], turns, [])]
    out: list[tuple[list[dict], list[dict], list[dict]]] = []
    context_turns = max(0, context_turns)
    for i in range(0, len(turns), max_turns):
        end = min(len(turns), i + max_turns)
        before = turns[max(0, i - context_turns):i]
        batch = turns[i:end]
        after = turns[end:min(len(turns), end + context_turns)]
        out.append((before, batch, after))
    return out


def normalize_digit_spans(text: str) -> str:
    """Collapse hyphen/space-separated digit runs (e.g. 3-5-2-0-1 → 35201)."""
    if not text or text.strip() == "[unclear]":
        return text

    def repl(m: re.Match[str]) -> str:
        raw = m.group(0).translate(_ARABIC_INDIC)
        digits = re.sub(r"\D", "", raw)
        return digits if len(digits) >= 3 else m.group(0)

    return _DIGIT_SEP_RE.sub(repl, text)


# Spoken digit names (English/Urdu ASR spellings) → ASCII. General lexicon, not call-specific.
_SPOKEN_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "زیرو": "0",
    "صفر": "0",
    "oh": "0",
    "o": "0",
    "او": "0",
    "one": "1",
    "ون": "1",
    "وان": "1",
    "two": "2",
    "too": "2",
    "ٹو": "2",
    "تو": "2",
    "three": "3",
    "تری": "3",
    "تھری": "3",
    "تھی": "3",  # Whisper often drops ر from تھری
    "tree": "3",
    "four": "4",
    "for": "4",
    "فور": "4",
    "فار": "4",
    "five": "5",
    "فائیو": "5",
    "فایو": "5",
    "پائیو": "5",
    "پایو": "5",
    "پائو": "5",
    "six": "6",
    "سکس": "6",
    "سیکس": "6",
    "ٹیک": "6",  # common Whisper mishear of "six" in digit dictation
    "seven": "7",
    "سیون": "7",
    "سیون": "7",
    "eight": "8",
    "ایٹ": "8",
    "ایت": "8",
    "nine": "9",
    "نائن": "9",
    "ناین": "9",
}
# "ڈبل سی" / "double C" — سی alone is only a six when preceded by double/triple.
_SPOKEN_DIGIT_AFTER_DOUBLE: dict[str, str] = {
    "سی": "6",
    "c": "6",
    "سیکس": "6",
    "سکس": "6",
    "سیون": "7",
    "سیون": "7",
}
# Unicode word chars — Arabic comma/punctuation stay outside tokens ("نائن،" → نائن).
_SPOKEN_DIGIT_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
_DIGIT_FILLERS = {
    "sir",
    "sar",
    "سر",
    "جی",
    "ji",
    "haan",
    "ہاں",
    "yes",
    "ok",
    "اوکے",
    "اوکی",
    "اے",  # filler / "a" before digit names
    "اےے",
}
_DOUBLE_MARKERS = {"double", "ڈبل", "دبل", "dbl"}
_TRIPLE_MARKERS = {"triple", "ٹرپل", "ترپل", "tpl"}


def _digit_token_value(tok: str, *, after_repeat: bool = False) -> str | None:
    low = tok.lower()
    if re.fullmatch(r"[0-9]", tok):
        return tok
    if after_repeat and (
        low in _SPOKEN_DIGIT_AFTER_DOUBLE or tok in _SPOKEN_DIGIT_AFTER_DOUBLE
    ):
        return _SPOKEN_DIGIT_AFTER_DOUBLE.get(low) or _SPOKEN_DIGIT_AFTER_DOUBLE.get(tok)
    return _SPOKEN_DIGIT_WORDS.get(low) or _SPOKEN_DIGIT_WORDS.get(tok)


def looks_like_digit_dictation(text: str) -> bool:
    """True when a turn is mostly spoken digit names / digit chars (any speaker)."""
    if not text or text.strip() == "[unclear]":
        return False
    raw = text.translate(_ARABIC_INDIC).strip()
    compact = re.sub(r"[\s\-–—./،,]+", "", raw)
    if re.fullmatch(r"[0-9]{2,18}", compact):
        return True
    # If normalize collapses to a digit string, treat as dictation (handles
    # trailing "شکریہ" etc. after a spoken-number run — any call).
    collapsed = normalize_spoken_digit_turn(text)
    if collapsed != text.strip() and re.fullmatch(r"[0-9]{2,18}", collapsed):
        return True
    tokens = _SPOKEN_DIGIT_TOKEN_RE.findall(raw)
    if not tokens or len(tokens) > 24:
        return False
    digit_hits = 0
    accounted = 0
    i = 0
    while i < len(tokens):
        low = tokens[i].lower()
        if low in _DOUBLE_MARKERS or low in _TRIPLE_MARKERS:
            if i + 1 < len(tokens) and _digit_token_value(
                tokens[i + 1], after_repeat=True
            ):
                digit_hits += 2
                accounted += 2
                i += 2
                continue
        if _digit_token_value(tokens[i]):
            digit_hits += 1
            accounted += 1
            i += 1
            continue
        if low in _DIGIT_FILLERS:
            accounted += 1
            i += 1
            continue
        i += 1
    # Majority accounted (digits + fillers); need a real digit run.
    return digit_hits >= 2 and accounted >= max(2, int(0.5 * len(tokens)))


def normalize_spoken_digit_turn(text: str) -> str:
    """If a short turn is mostly spoken digit names, collapse to ASCII digits.

    Handles Urdu-script ASR of English digit words (ٹو فور فائیو → 245),
    double/triple markers (ڈبل سکس → 66), and common Whisper near-misses
    (تھی≈تھری) without inventing digits for normal sentences.
    """
    if not text or text.strip() == "[unclear]":
        return text
    raw = text.translate(_ARABIC_INDIC).strip()
    # Already mostly digits
    compact = re.sub(r"[\s\-–—./،,]+", "", raw)
    if re.fullmatch(r"[0-9]{2,18}", compact):
        return compact

    tokens = _SPOKEN_DIGIT_TOKEN_RE.findall(raw)
    # Phone dictation can be 11 spoken names + fillers; allow headroom.
    if not tokens or len(tokens) > 24:
        return text
    digits: list[str] = []
    mapped = 0
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        # double/triple <digit> → repeat
        if low in _DOUBLE_MARKERS or low in _TRIPLE_MARKERS:
            reps = 3 if low in _TRIPLE_MARKERS else 2
            if i + 1 >= len(tokens):
                break
            d = _digit_token_value(tokens[i + 1], after_repeat=True)
            if d is None:
                if mapped < 2:
                    return text
                break
            digits.extend([d] * reps)
            mapped += reps
            i += 2
            continue
        d = _digit_token_value(tok)
        if d is not None:
            digits.append(d)
            mapped += 1
            i += 1
            continue
        if low in _DIGIT_FILLERS:
            i += 1
            continue
        # Unknown token — abort if we already have few digits (likely not dictation)
        if mapped < 2:
            return text
        # Trailing garbage after a digit run: stop
        break
    if mapped >= 2 and len(digits) >= 2:
        return "".join(digits)
    return text


# --- Call-center English/Urdu loan phrases (phonetic classes, not call-specific) ---

# Whisper often renders "date of birth" as Urdu mush (ڈیٹو برڈ / ورڈیٹو برڈ / …).
_DOB_PHRASE_RE = re.compile(
    r"(?:"
    r"date\s*of\s*birth|d\.?\s*o\.?\s*b\.?"
    r"|تاریخ\s*پیدائش"
    # Trailing ھ/ه runs (برتھھ) are common Whisper stutter — consume them.
    r"|ڈ[یی]?ٹ\s*آف\s*بر[تھثڈدهہ]+"
    r"|ڈ[یی]?ٹو\s*بر[ڈدتھثهہ]+"
    r"|و?ر?ڈ[یی]?ٹو\s*بر[ڈدتھثهہ]+"
    r"|ر[یی]ٹ\s*آف\s*بر[تھثڈدهہ]+"
    # Local-model / Whisper: ڈےٹو برس / ڈےٹ آف برس
    r"|ڈ[ےیي]?ٹو?\s*بر[سشصث]"
    r"|ڈ[ےیي]?ٹ\s*آف\s*بر[سشصث]"
    r")",
    re.IGNORECASE,
)
# "tattoo pet/bird" mush → DOB only in KYC/confirm neighbourhoods (avoids random false hits).
_DOB_TATTOO_MUSH_RE = re.compile(
    r"ٹ[یی]?ٹو\s*(?:پیٹ|پٹ|بر[ڈد])",
    re.IGNORECASE,
)
_DOB_CONTEXT_RE = re.compile(
    r"(والدہ|والد|پیدائش|کنفرم|کنسپ|بتائ|نام\s*ور|date|birth|DOB)",
    re.IGNORECASE,
)
# Whisper / local LLM: کنسپ / کنسپٹ / کنفارم → کنفرم (KYC confirm ask).
_CONFIRM_KIJIYE_RE = re.compile(r"کنسپ(?:ٹ|ت)?\s*(کیج)", re.IGNORECASE)
_CONFIRM_WORD_RE = re.compile(r"کنفارم|confirm", re.IGNORECASE)

# "khush amdeed" → خوش آمدید (often stuffed into the Agent name slot).
_KHUSH_AMDEED_RE = re.compile(
    r"(?:"
    r"خوش\s*آمدید"
    r"|خ[شس]ام\s*(?:آمدید|امدید|دید|مدید)"
    r"|بشام\s*(?:دید|مدید|آمدید)"
    r"|کش\s*(?:آمدید|امدید|دید)"
    r"|khush\s*amdeed|khushaamdeed"
    r")",
    re.IGNORECASE,
)

# "feedback" closing cue
_FEEDBACK_PHRASE_RE = re.compile(
    r"(?:"
    r"feedback"
    r"|فیڈ\s*بیک"
    r"|فیڈبیک"
    r"|فیٹ\s*بیٹس?"
    r"|فیڈ\s*بیٹس?"
    r"|فیڈ\s*بیکس?"
    r")",
    re.IGNORECASE,
)

# Agents often say سلام علیکم (without leading ا) — treat as greeting too.
_GREETING_PREFIX = r"(?:السلام\s*علیکم|اسلام\s*علیکم|سلام\s*علیکم)"

_INTRO_NAME_SLOT_RE = re.compile(
    rf"(?P<head>^(?:{_GREETING_PREFIX})?[،,]?\s*(?:خوش\s*آمدید[،,]?\s*)?میں\s+)"
    r"(?P<name>.+?)"
    r"(?P<tail>\s+(?:سے\s+)?بات کر رہ[ایى] ہوں.*)$",
    re.DOTALL,
)


def normalize_callcenter_loan_phrases(text: str) -> str:
    """Map systematic Whisper mangling of common call-center English loans.

    Pattern classes only (DOB / خوش آمدید / feedback / confirm) — not call-specific.
    """
    if not text or text.strip() == "[unclear]":
        return text
    out = _DOB_PHRASE_RE.sub("ڈیٹ آف برتھ", text)
    if _DOB_CONTEXT_RE.search(out):
        out = _DOB_TATTOO_MUSH_RE.sub("ڈیٹ آف برتھ", out)
    out = _CONFIRM_KIJIYE_RE.sub(r"کنفرم \1", out)
    out = _CONFIRM_WORD_RE.sub("کنفرم", out)
    out = _FEEDBACK_PHRASE_RE.sub("فیڈبیک", out)
    out = _KHUSH_AMDEED_RE.sub("خوش آمدید", out)
    return out


def repair_khush_amdeed_as_intro_name(text: str) -> str:
    """If ASR stuffed 'خوش آمدید' into 'میں X سے بات…', pull it out of the name slot.

    Handles both the whole-slot case and mid-slot stuffing
    (e.g. میں … خوش آمدید، <mush> سے بات…).
    """
    if not text:
        return text
    raw = text.strip()
    m = _INTRO_NAME_SLOT_RE.match(raw)
    if not m:
        return text
    name = (m.group("name") or "").strip()
    if not name or not _KHUSH_AMDEED_RE.search(name):
        return text
    tail = m.group("tail") or ""
    head = (m.group("head") or "").strip()
    prefix = "السلام علیکم، " if "سلام" in head else ""
    gender = "رہی" if "رہی ہوں" in raw else "رہا"
    help_bit = ""
    if "مدد" in tail:
        help_bit = "، " + tail.split("ہوں", 1)[-1].strip(" ،,")
        if help_bit == "،":
            help_bit = ""
    # Remaining name after stripping welcome — keep only if it still looks like a name.
    remainder = _KHUSH_AMDEED_RE.sub(" ", name)
    remainder = re.sub(r"[،,]+", " ", remainder)
    remainder = re.sub(r"\s+", " ", remainder).strip()
    name_out = "[unclear]"
    if remainder and remainder != "[unclear]":
        toks = re.findall(r"[\w؀-ۿ]+", remainder)
        # Greeting/KYC words leaking into the name slot → not a real name.
        leaked = bool(
            re.search(
                r"(سلام|مدد|فرمائ|بتائ|شکریہ|فیڈبیک|کال)",
                remainder,
            )
        )
        if 1 <= len(toks) <= 3 and not leaked and not re.search(r"[A-Za-z]{3,}", remainder):
            name_out = remainder
    return (
        f"{prefix}خوش آمدید، میں {name_out} سے بات کر {gender} ہوں{help_bit}"
    ).strip(" ،")


_INTRO_NAME_RE = re.compile(
    rf"(?P<head>^(?:{_GREETING_PREFIX})[،,]?\s*(?:خوش\s*آمدید[،,]?\s*)?میں\s+)"
    r"(?P<name>.+?)"
    r"(?P<tail>\s+(?:سے\s+)?بات کر رہ[ایى] ہوں.*)$",
    re.DOTALL,
)
_BAD_INTRO_HINTS = (
    "اللہ حافظ",
    "شامدیت",
    "کال فرم",
    "کل فرم",
    "کل سلام",
    "بہنکت",
    "جانا سے",
    "جان سے",
    "مجھے جان",
    "خوش آمدید",
)


def scrub_garbled_self_intro(text: str) -> str:
    """Replace unintelligible agent self-intro names with [unclear] (no invented names)."""
    if not text:
        return text
    m = _INTRO_NAME_RE.match(text.strip())
    if not m:
        return text
    name = (m.group("name") or "").strip()
    if not name or name == "[unclear]":
        return text
    bad = any(h in name for h in _BAD_INTRO_HINTS)
    toks = re.findall(r"[\w؀-ۿ]+", name)
    # Commas / internal punctuation in the name slot almost always mean ASR mash.
    punct_mash = bool(re.search(r"[،,]", name))
    leaked_cues = bool(re.search(r"(سلام|مدد|فرمائ|بتائ|شکریہ|فیڈبیک)", name))
    # Org+name can be 2–3 tokens; 4+, punct mash, leaked cues, or Latin → [unclear]
    if not (
        bad
        or punct_mash
        or leaked_cues
        or len(toks) >= 4
        or re.search(r"[A-Za-z]{3,}", name)
    ):
        return text
    gender = "رہی" if "رہی ہوں" in text else "رہا"
    rest = ""
    tail = m.group("tail") or ""
    if "ہوں" in tail:
        rest = tail.split("ہوں", 1)[1]
    # head already includes optional خوش آمدید before میں when present.
    return f"{m.group('head')}[unclear] سے بات کر {gender} ہوں{rest}".strip()


_GREETING_CUES_RE = re.compile(
    r"(السلام\s*علیکم|اسلام\s*علیکم|سلام\s*علیکم|وعلیکم\s*السلام|مدد\s*کر|فرمائیں|فرمایں)",
    re.IGNORECASE,
)

_CLOSING_CUE_RE = re.compile(
    r"(شکریہ|شکریہ|فیڈبیک|feedback|اللہ\s*حافظ|خدا\s*حافظ|گڈ\s*بائی|goodbye|"
    r"ختم|اختتام|کال\s*کرنے)",
    re.IGNORECASE,
)


def _canonical_agent_closing(*, feminine: bool = False) -> str:
    """Structure-only closing when ASR is mush — no invented org/product."""
    _ = feminine
    return "شکریہ، کال کے اندر فیڈبیک دیجیے گا۔ اللہ حافظ۔"


def _closing_is_mashed(text: str) -> bool:
    """True when closing cues sit inside otherwise unusable ASR leftovers."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t:
        return True
    stripped = _CLOSING_CUE_RE.sub(" ", t)
    stripped = _FEEDBACK_PHRASE_RE.sub(" ", stripped)
    stripped = re.sub(r"[،,.۔!؟?\s]+", " ", stripped).strip()
    if not stripped:
        return False
    toks = re.findall(r"[\w؀-ۿ]+", stripped)
    # After removing thanks/feedback/goodbye spans, more than a few leftover
    # content tokens usually means surrounding ASR mash.
    if len(toks) >= 4:
        return True
    if re.search(r"[A-Za-z]{3,}", stripped):
        return True
    return False


def repair_garbled_agent_closing(
    text: str,
    original: str,
    *,
    closing_slot: bool = False,
) -> str:
    """Last Agent turn(s) only: structure-only close for true ASR garbage.

    Requires a phonetic closing cue (thanks / feedback / goodbye class).
    Never rewrites long substantive turns (process/policy speech that happens
    to contain شکریہ) — that destroyed real dialogue in local batches.
    """
    if not closing_slot:
        return text
    proposed = (text or "").strip()
    orig = (original or "").strip()
    if not proposed or proposed == "[unclear]":
        return proposed or orig
    # Long turns are process/content — never collapse to a stock goodbye.
    if len(proposed) > 110 or len(orig) > 110:
        return proposed
    has_cue = bool(_CLOSING_CUE_RE.search(proposed) or _CLOSING_CUE_RE.search(orig))
    if not has_cue:
        return proposed
    # Clear short closing — keep as-is.
    if (
        len(proposed) <= 90
        and _CLOSING_CUE_RE.search(proposed)
        and not _is_garbage_opening(proposed)
        and not _closing_is_mashed(proposed)
    ):
        return proposed
    if _is_garbage_opening(proposed) or _closing_is_mashed(proposed):
        feminine = ("رہی" in proposed) or ("رہی" in orig) or ("سکتی" in (proposed + orig))
        return _canonical_agent_closing(feminine=feminine)
    return proposed


def _canonical_agent_opening(*, feminine: bool = False) -> str:
    """Structure-only opening when ASR is mush — org/name stay [unclear]."""
    if feminine:
        return (
            "السلام علیکم، میں [unclear] سے بات کر رہی ہوں، "
            "فرمائیں کیا مدد کر سکتی ہوں آپ کی؟"
        )
    return (
        "السلام علیکم، میں [unclear] سے بات کر رہا ہوں، "
        "میں آپ کی کیا مدد کر سکتا ہوں؟"
    )


def _is_garbage_opening(text: str) -> bool:
    """True only for near-unusable ASR openings (not merely missing سلام/مدد cues)."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t or t == "[unclear]":
        return True
    content = re.sub(r"\[unclear\]", " ", t, flags=re.IGNORECASE)
    content = re.sub(r"\s+", " ", content).strip()
    if len(content) < 10:
        return True
    urdu = len(re.findall(r"[\u0600-\u06FF]", content))
    latin = len(re.findall(r"[A-Za-z]", content))
    # Mostly Latin/noise with almost no Urdu → garbage
    if urdu < 8 and latin >= max(3, urdu):
        return True
    toks = [x for x in re.findall(r"[\w؀-ۿ]+", content) if len(x) > 1]
    if len(toks) < 3:
        return True
    # Long runs of the same character / keyboard mash
    if re.search(r"(.)\1{4,}", content):
        return True
    return False


def _too_inventive_rewrite(original: str, proposed: str) -> bool:
    """True when the model replaced ASR with largely unsupported fluent text.

    Token overlap is the main signal (Urdu char-ratio alone is unreliable on
    short strings). Applies to every call/turn — no call-specific phrases.
    """
    orig = re.sub(r"\s+", " ", (original or "").strip())
    prop = re.sub(r"\s+", " ", (proposed or "").strip())
    if not orig or not prop or prop == "[unclear]" or prop == orig:
        return False
    # Digit / light normalization is fine even if string similarity drops.
    if _DIGITS_ONLY_RE.fullmatch(prop.replace(" ", "")):
        return False

    def _toks(s: str) -> set[str]:
        return {
            t
            for t in re.findall(r"[\w؀-ۿ]+", s.lower())
            if len(t) > 2
            and t
            not in {
                "میں",
                "آپ",
                "ہے",
                "ہیں",
                "کے",
                "کی",
                "کو",
                "سے",
                "اور",
                "جی",
                "پلیز",
                "please",
                "ہوں",
                "رہا",
                "رہی",
            }
        }

    o, p = _toks(orig), _toks(prop)
    if not o:
        return SequenceMatcher(None, orig, prop).ratio() < 0.3
    overlap = len(o & p) / max(1, len(o))
    if overlap >= 0.2:
        return False
    # Low overlap but only a shorter cleanup / truncation → keep.
    if len(prop) <= max(12, int(0.65 * len(orig))):
        return False
    return True


def repair_garbled_agent_opening(
    text: str,
    original: str,
    *,
    opening_slot: bool = False,
) -> str:
    """First Agent turn only: canonical template only for true ASR garbage.

    Later Agent turns (CNIC/KYC asks in the opening window) are left alone.
    """
    if not opening_slot:
        return text

    proposed = (text or "").strip()
    orig = (original or "").strip()
    if _GREETING_CUES_RE.search(proposed):
        return scrub_garbled_self_intro(proposed)

    # Model stripped a real greeting — keep original cues, scrub garbled name only.
    if _GREETING_CUES_RE.search(orig):
        return scrub_garbled_self_intro(orig)

    # Usable ASR without سلام/مدد cues → keep it (do not clone one stock greeting).
    if not _is_garbage_opening(orig):
        return scrub_garbled_self_intro(orig)

    # Orig is garbage; keep a non-inventive model cleanup if it has real content.
    if proposed and not _is_garbage_opening(proposed) and not _too_inventive_rewrite(orig, proposed):
        return scrub_garbled_self_intro(proposed)

    feminine = ("رہی ہوں" in proposed) or ("رہی ہوں" in orig) or ("سکتی" in (proposed + orig))
    return _canonical_agent_opening(feminine=feminine)


def _short_dictation_candidate(text: str) -> bool:
    """Guard structured-value edits: never replace a normal sentence with digits."""
    text = text.strip()
    words = re.findall(r"[\w؀-ۿ]+", text)
    return bool(text) and len(words) <= 7


def _parse_json_array(text: str) -> list[dict]:
    """Parse a JSON array even when a model wrapped it in a Markdown fence."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start < 0 or end < start:
        return []
    try:
        value = json.loads(cleaned[start:end + 1])
    except (json.JSONDecodeError, TypeError):
        return []
    return value if isinstance(value, list) else []


# Groq (and some other Cloudflare fronts) reject Python-urllib's default UA with 403/1010.
_HTTP_USER_AGENT = "QOC-transcript-corrector/1.0"
_GROQ_MAX_OUT = 900
_groq_itpm_events: list[tuple[float, int]] = []


def _groq_itpm_limit() -> int:
    # Free/on_demand ITPM is often 7k — leave headroom so a full prompt still fits.
    return max(1000, _env_int("GROQ_ITPM_LIMIT", 6500))


def _estimate_prompt_tokens(messages: list[dict]) -> int:
    """Rough token estimate for pacing (Urdu/Latin mix ≈ 2 chars/token)."""
    text = "\n".join(str(m.get("content") or "") for m in messages)
    return max(64, len(text) // 2)


def _parse_retry_after_seconds(raw: str, headers: object | None, attempt: int) -> float:
    """Prefer provider 'try again in Xs/ms' / Retry-After; else backoff."""
    if headers is not None:
        try:
            ra = headers.get("Retry-After")  # type: ignore[attr-defined]
            if ra is not None:
                return max(0.25, float(ra))
        except (TypeError, ValueError, AttributeError):
            pass
    m = re.search(
        r"try again in\s+([\d.]+)\s*(ms|s(?:ec(?:onds?)?)?)\b",
        raw or "",
        re.IGNORECASE,
    )
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        sec = val / 1000.0 if unit.startswith("ms") else val
        return max(0.25, sec + 0.15)
    # ITPM windows need longer waits than RPM — escalate up to ~60s.
    return min(60.0, 6.0 * attempt)


def _groq_pace(need_tokens: int) -> None:
    """Stay under Groq input-tokens-per-minute so batches don't thrash on 429."""
    import time

    limit = _groq_itpm_limit()
    need = max(1, int(need_tokens))
    if need > limit:
        # Single prompt larger than the minute budget — still try; retry will wait.
        print(
            f"[warn] Groq prompt ~{need} tokens exceeds ITPM budget {limit}; "
            "expect slow retries (lower LLM_CONTEXT_TURNS or upgrade tier)"
        )
        return
    while True:
        now = time.monotonic()
        cutoff = now - 60.0
        global _groq_itpm_events
        _groq_itpm_events = [(t, n) for t, n in _groq_itpm_events if t >= cutoff]
        used = sum(n for _, n in _groq_itpm_events)
        if used + need <= limit or not _groq_itpm_events:
            return
        # Wait until enough of the oldest usage ages out of the 60s window.
        oldest_t, _oldest_n = _groq_itpm_events[0]
        wait = max(0.5, (oldest_t + 60.0) - now + 0.05)
        print(f"[pace] Groq ITPM {used}+{need}>{limit}; waiting {wait:.1f}s…")
        time.sleep(wait)


def _groq_record_usage(tokens: int) -> None:
    import time

    _groq_itpm_events.append((time.monotonic(), max(1, int(tokens))))


def _http_json(
    url: str,
    payload: dict,
    headers: dict,
    timeout: int = 180,
    retries: int = 3,
) -> dict:
    """POST JSON with retries for rate-limits and flaky upstreams."""
    import time

    body = json.dumps(payload).encode("utf-8")
    merged = {"User-Agent": _HTTP_USER_AGENT, **headers}
    # Groq ITPM 429s often need many short waits across a long call.
    if "groq.com" in (url or "").lower():
        retries = max(retries, 10)
    last_exc: BaseException | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, data=body, headers=merged, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            # Retry rate-limits / upstream blips; fail fast on 4xx like bad model id.
            if exc.code in {408, 429, 500, 502, 503, 504} and attempt < retries:
                wait = (
                    _parse_retry_after_seconds(raw, getattr(exc, "headers", None), attempt)
                    if exc.code == 429
                    else float(2 * attempt)
                )
                print(
                    f"[warn] LLM HTTP {exc.code}; retry {attempt}/{retries} "
                    f"in {wait:.2f}s…"
                )
                time.sleep(wait)
                last_exc = RuntimeError(f"Cloud LLM HTTP {exc.code}: {raw[:500]}")
                continue
            raise RuntimeError(f"Cloud LLM HTTP {exc.code}: {raw[:500]}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_exc = exc
            if attempt < retries:
                print(f"[warn] LLM connection error ({exc}); retry {attempt}/{retries}…")
                time.sleep(2 * attempt)
                continue
            raise
    raise RuntimeError(f"LLM request failed after {retries} tries: {last_exc}")


PII_NAME_PROMPT = """You find personal names in Pakistani bank call-center transcripts (Urdu, often mixed with English; ASR text may be misspelled).
Return ONLY JSON: {"names": ["..."]}
Include every name of a real person: customer, agent, family members (mother/father/husband), anyone named.
Copy each name EXACTLY as written in the transcript, including misspelled variants; list every distinct spelling separately.
Include full names and standalone first/last names when they appear alone.
Do NOT include: bank, company, product, program, or place names (e.g. BISP, بے نظیر انکم سپورٹ, EasyPaisa, cities, roads), titles alone (سر, میڈم, صاحب), or common words.
If there are no names, return {"names": []}."""


class TranscriptCorrector:
    """Backend-agnostic ASR transcript corrector."""

    def __init__(
        self,
        model: str | None = None,
        glossary: str | None = None,
        max_turns: int | None = None,
        temperature: float = 0.0,
        backend: str | None = None,
        context_turns: int | None = None,
    ):
        raw_backend = (backend or _env("LLM_BACKEND", "ollama")).strip().lower()
        if raw_backend in {"cloud", "openrouter"}:
            self.backend = "openrouter"
        elif raw_backend in {"openai", "openai_compatible"}:
            self.backend = "openai"
        else:
            self.backend = "ollama"

        self.glossary = glossary if glossary is not None else _env("LLM_GLOSSARY", DEFAULT_GLOSSARY)
        # Smaller batches → fewer shape failures; 6 is a good accuracy/speed tradeoff.
        self.max_turns = max_turns if max_turns is not None else _env_int("LLM_CHUNK_TURNS", 6)
        self.context_turns = (
            context_turns if context_turns is not None else _env_int("LLM_CONTEXT_TURNS", 8)
        )
        self.max_output_tokens = _env_int("LLM_MAX_OUTPUT_TOKENS", 4000)
        self.structured_recovery = _env_bool("LLM_STRUCTURED_RECOVERY", False)
        self.temperature = temperature
        # Best-effort determinism for OpenAI / Ollama (cache is the hard guarantee).
        self.seed = _env_int("LLM_SEED", 42)
        # Mask before cloud LLM calls only. Local Ollama keeps raw text on-box.
        env_pii = _env_bool("PII_MASKING", True)
        self.pii_masking = bool(env_pii and self.backend != "ollama")
        self.redactor = Redactor(mask_names=_env_bool("PII_MASK_NAMES", True))
        # JSONL of exactly what each LLM request contained (set per job by the API).
        self.payload_log: Path | None = None
        self.name_detector = _env("PII_NAME_DETECTOR", "ollama").strip().lower()
        self.pii_ollama_host = _env("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        self.pii_ollama_model = _env("PII_OLLAMA_MODEL", "qwen3.8:27b-iq4xs")
        self.is_groq = False

        if self.backend == "openrouter":
            base = _env("LLM_API_BASE", "https://openrouter.ai/api/v1").rstrip("/")
            # UI may flip backend while .env still points at OpenAI
            if "openai.com" in base.lower() or not base:
                base = "https://openrouter.ai/api/v1"
            self.api_base = base
            self.model = model or _env("LLM_MODEL", OPENROUTER_QWEN_FAST)
            # Prefer dedicated OpenRouter key so OpenAI key in LLM_API_KEY does not leak here
            self.api_key = (
                _env("OPENROUTER_API_KEY", "")
                or (_env("LLM_API_KEY", "") if _env("LLM_API_KEY", "").startswith("sk-or-") else "")
            )
            if not self.api_key:
                raise RuntimeError(
                    "OpenRouter needs OPENROUTER_API_KEY in .env (or LLM_API_KEY=sk-or-…). "
                    "Get a key at https://openrouter.ai/keys"
                )
            print(f"LLM corrector [openrouter] ({self.model}) @ {self.api_base}")
        elif self.backend == "openai":
            base = _env("LLM_API_BASE", "https://api.openai.com/v1").rstrip("/")
            if "openrouter" in base.lower() or not base:
                base = "https://api.openai.com/v1"
            self.api_base = base
            self.model = model or _env("LLM_MODEL", "gpt-4o-mini")
            if "groq.com" in base.lower():
                self.is_groq = True
                key = (
                    _env("GROQ_API_KEY", "")
                    or _env("OPENAI_API_KEY", "")
                    or _env("LLM_API_KEY", "")
                )
                # Prefer a real Groq key; ignore OpenRouter / OpenAI project keys here
                if key.startswith("sk-or-") or key.startswith("sk-proj-"):
                    key = _env("GROQ_API_KEY", "")
                self.api_key = key
                if not self.api_key:
                    raise RuntimeError(
                        "Groq needs GROQ_API_KEY in .env (https://console.groq.com/keys)"
                    )
                # Groq completion hard-cap; dialogue JSON must stay small.
                self.max_output_tokens = min(self.max_output_tokens, _GROQ_MAX_OUT)
                print(
                    f"LLM corrector [groq] ({self.model}) @ {self.api_base} "
                    f"(ITPM pace≤{_groq_itpm_limit()}, max_out={self.max_output_tokens})"
                )
            else:
                key = _env("OPENAI_API_KEY", "") or _env("LLM_API_KEY", "")
                # Do not send an OpenRouter key to api.openai.com
                if key.startswith("sk-or-"):
                    key = _env("OPENAI_API_KEY", "")
                self.api_key = key
                if not self.api_key:
                    raise RuntimeError("OpenAI needs OPENAI_API_KEY or LLM_API_KEY in .env")
                print(f"LLM corrector [openai] ({self.model}) @ {self.api_base}")
        else:
            self.host = _env("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            self.model = model or _env("LLM_MODEL", "qwen3.8:27b-iq4xs")
            print(f"LLM corrector [ollama] ({self.model}) @ {self.host}")

    def _chat(self, user: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        if self.backend == "ollama":
            return self._chat_ollama(messages)
        return self._chat_openai(messages)

    def _chat_ollama(self, messages: list[dict]) -> str:
        if self.pii_masking:
            messages = self.redactor.mask_messages(messages)
        if self.payload_log is not None:
            self._log_payload(messages)
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_predict": self.max_output_tokens,
                "num_ctx": OLLAMA_NUM_CTX,
            },
            "messages": messages,
        }
        try:
            data = _http_json(
                f"{self.host}/api/chat",
                payload,
                {"Content-Type": "application/json"},
            )
        except RuntimeError as exc:
            msg = str(exc)
            if "404" in msg or "not found" in msg.lower():
                raise RuntimeError(
                    f"Ollama model '{self.model}' not found. Pull it first:\n"
                    f"  ollama pull {self.model}\n"
                    f"Then retry. ({exc})"
                ) from exc
            raise
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host}. Install from https://ollama.com "
                f"then run: ollama pull {self.model}\n({exc})"
            ) from exc
        used = int(data.get("prompt_eval_count") or 0) + int(data.get("eval_count") or 0)
        if used >= OLLAMA_NUM_CTX - 32:
            print(
                f"[warn] Ollama context full ({used}/{OLLAMA_NUM_CTX} tokens); prompt may have been "
                "truncated — raise OLLAMA_NUM_CTX if the GPU has room"
            )
        content = ((data.get("message") or {}).get("content") or "").strip()
        return self.redactor.unmask(content) if self.pii_masking else content

    def _chat_openai(self, messages: list[dict]) -> str:
        if self.pii_masking:
            messages = self.redactor.mask_messages(messages)
        if self.payload_log is not None:
            self._log_payload(messages)
        est_in = _estimate_prompt_tokens(messages)
        if getattr(self, "is_groq", False) or "groq.com" in getattr(
            self, "api_base", ""
        ).lower():
            _groq_pace(est_in)
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_output_tokens,
            "messages": messages,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if self.backend == "openrouter":
            headers["HTTP-Referer"] = _env("LLM_HTTP_REFERER", "https://localhost/qoc")
            headers["X-Title"] = _env("LLM_APP_TITLE", "QOC transcript corrector")
        try:
            data = _http_json(f"{self.api_base}/chat/completions", payload, headers)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Cloud LLM HTTP {exc.code}: {body[:500]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach {self.api_base}: {exc}") from exc
        # Prefer provider usage when present; else keep estimate for ITPM pacing.
        if getattr(self, "is_groq", False) or "groq.com" in getattr(
            self, "api_base", ""
        ).lower():
            usage = data.get("usage") or {}
            used = int(usage.get("prompt_tokens") or usage.get("prompt_tokens_count") or 0)
            _groq_record_usage(used if used > 0 else est_in)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty LLM response: {data!r}"[:400])
        choice = choices[0]
        finish = choice.get("finish_reason") or choice.get("native_finish_reason")
        if finish and finish not in {"stop", "end_turn", "STOP"}:
            print(f"[warn] LLM finish_reason={finish!r} (reply may be truncated; raise LLM_MAX_OUTPUT_TOKENS)")
        content = ((choice.get("message") or {}).get("content") or "").strip()
        return self.redactor.unmask(content) if self.pii_masking else content

    def prime_pii(self, turns: list[dict]) -> list[str]:
        """Find person names locally so correction/scoring LLM calls never see them.

        Name detection itself uses unmasked text (required to find names). Fails closed:
        if masking is on and the local detector errors, no correction/scoring call is made.
        """
        if not (self.pii_masking and self.redactor.mask_names) or self.name_detector != "ollama":
            return []
        found: list[str] = []
        chunk = 40
        for i in range(0, len(turns), chunk):
            text = format_turns(turns[i : i + chunk])
            if not text.strip():
                continue
            payload = {
                "model": self.pii_ollama_model,
                "stream": False,
                "format": "json",
                "think": False,
                "options": {"temperature": 0, "seed": self.seed, "num_ctx": OLLAMA_NUM_CTX},
                "messages": [
                    {"role": "system", "content": PII_NAME_PROMPT},
                    {"role": "user", "content": text},
                ],
            }
            try:
                data = _http_json(
                    f"{self.pii_ollama_host}/api/chat",
                    payload,
                    {"Content-Type": "application/json"},
                )
            except (urllib.error.URLError, OSError, RuntimeError) as exc:
                raise RuntimeError(
                    f"PII name detection needs local Ollama at {self.pii_ollama_host} "
                    f"(model {self.pii_ollama_model}); refusing to send unmasked names to the LLM. ({exc})"
                ) from exc
            raw = ((data.get("message") or {}).get("content") or "").strip()
            try:
                names = json.loads(raw).get("names") or []
            except (ValueError, AttributeError) as exc:
                raise RuntimeError(f"PII name detection returned invalid JSON: {raw[:200]!r}") from exc
            found.extend(str(n) for n in names if isinstance(n, str))
        self.redactor.add_names(found)
        self.redactor.add_name_variants(format_turns(turns))
        print(f"PII name detection [ollama {self.pii_ollama_model}]: {len(self.redactor.names)} name term(s)")
        return found

    def _log_payload(self, messages: list[dict]) -> None:
        from datetime import datetime, timezone

        entry = {
            "at": datetime.now(timezone.utc).isoformat(),
            "backend": self.backend,
            "model": self.model,
            "pii_masking": self.pii_masking,
            "messages": messages,
        }
        try:
            self.payload_log.parent.mkdir(parents=True, exist_ok=True)
            with self.payload_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"[warn] cloud payload log failed: {exc}")

    def _build_user_prompt(
        self,
        before: list[dict],
        batch: list[dict],
        after: list[dict],
        *,
        index_base: int = 0,
        repair_hint: str | None = None,
    ) -> str:
        n = len(batch)
        indices = ", ".join(str(index_base + i) for i in range(n))
        parts = [
            "Glossary (use ONLY when phonetics clearly support that exact term; "
            "never swap glossary words for DOB/والدہ/dept/org — prefer [unclear]):\n"
            f"{self.glossary}",
            "",
            "Edit text only. Do not change speakers, timestamps, count, or order. "
            "Use both speakers and context to repair ASR. Never invent digits, names, "
            "orgs, or facts. Prefer [unclear] over a wrong glossary substitution.",
            "",
        ]
        if repair_hint:
            parts.extend([repair_hint, ""])
        if before:
            parts.append(
                "EARLIER CONTEXT (reference only — do NOT include in JSON):\n\n"
                + format_turns_for_review(before)
            )
            parts.append("")
        parts.append(
            f"CORRECT these {n} turn(s). Return JSON with exactly indices [{indices}]:\n\n"
            f"{format_turns_indexed(batch, start_index=index_base)}"
        )
        if after:
            parts.extend(
                [
                    "",
                    "LATER CONTEXT (reference only — do NOT include in JSON):\n\n"
                    + format_turns_for_review(after),
                ]
            )
        parts.append(
            f'\nRespond with ONLY: {{"turns":[{{"i":{index_base},"text":"..."}}, ...]}} '
            f"({n} objects, every index once)."
        )
        return "\n".join(parts)

    @staticmethod
    def _same_turn_identity(original: dict, returned: dict, tol: float = 1.0) -> bool:
        """Speaker must match; timestamps may drift (models often reformat times)."""
        try:
            return (
                returned.get("speaker") == original.get("speaker")
                and abs(float(returned.get("start", -1)) - float(original["start"])) <= tol
                and abs(float(returned.get("end", -1)) - float(original["end"])) <= tol
            )
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _align_batch(
        batch: list[dict], parsed: list[dict]
    ) -> list[tuple[dict, dict]] | None:
        """Match LLM turns to originals by speaker+time (order may differ)."""
        if len(parsed) != len(batch):
            return None
        remaining = list(range(len(batch)))
        pairs: list[tuple[dict, dict]] = []
        for new in parsed:
            hit: int | None = None
            for i in remaining:
                if TranscriptCorrector._same_turn_identity(batch[i], new):
                    hit = i
                    break
            if hit is None:
                # Unique remaining same-speaker fallback (timestamp reformatted oddly).
                same = [
                    i
                    for i in remaining
                    if batch[i].get("speaker") == new.get("speaker")
                ]
                if len(same) == 1:
                    hit = same[0]
            if hit is None:
                return None
            remaining.remove(hit)
            pairs.append((batch[hit], new))
        return pairs

    @staticmethod
    def _batch_usable(batch: list[dict], parsed: list[dict]) -> bool:
        """Accept when count matches and every turn maps to an original identity."""
        return TranscriptCorrector._align_batch(batch, parsed) is not None

    def _is_glossary_dump(self, text: str) -> bool:
        """True when the model pasted glossary / prompt terms as a whole turn."""
        cleaned = re.sub(r"[،,.;:۔\s]+", " ", (text or "").strip()).strip()
        if not cleaned or cleaned == "[unclear]":
            return False
        gloss_parts = [
            re.sub(r"[،,.;:۔\s]+", " ", p).strip().lower()
            for p in re.split(r"[،,]", self.glossary or "")
            if p.strip()
        ]
        gloss_parts = [p for p in gloss_parts if p]
        if not gloss_parts:
            return False
        low = cleaned.lower()
        # Exact / near-exact paste of the whole glossary line
        gloss_line = re.sub(r"[،,.;:۔\s]+", " ", self.glossary).strip().lower()
        if gloss_line and (low == gloss_line or SequenceMatcher(None, low, gloss_line).ratio() >= 0.85):
            return True
        hits = sum(1 for p in gloss_parts if p in low)
        words = cleaned.split()
        # Short turn dominated by glossary tokens → reject
        return len(words) <= 12 and hits >= max(3, int(0.6 * len(gloss_parts[:8])))

    def _accept_turn_text(
        self,
        original: str,
        proposed: str,
        *,
        speaker: str | None = None,
        opening_slot: bool = False,
        closing_slot: bool = False,
    ) -> str:
        """Keep ASR when LLM invents glossary paste, empties a turn, or invents openings."""
        orig = (original or "").strip()
        text = (proposed or "").strip() or orig
        text = normalize_digit_spans(text)
        text = normalize_spoken_digit_turn(text)
        text = normalize_callcenter_loan_phrases(text)
        orig_norm = normalize_callcenter_loan_phrases(
            normalize_spoken_digit_turn(normalize_digit_spans(orig))
        )
        # Model often wipes spoken digit dictation to [unclear] (esp. Agent-channel
        # bleed). Prefer normalized ASR digits over discarding the number.
        if (
            text.strip() in {"", "[unclear]"}
            and looks_like_digit_dictation(orig)
        ):
            recovered = normalize_spoken_digit_turn(normalize_digit_spans(orig))
            if recovered and recovered.strip() not in {"", "[unclear]"}:
                text = recovered
        if self._is_glossary_dump(text) and not self._is_glossary_dump(orig):
            text = orig_norm
        # General anti-invention: unsupported fluent rewrites revert to ASR
        # (opening slot may then map ASR mush → canonical structure below).
        if _too_inventive_rewrite(orig, text):
            text = orig_norm
        if speaker == "Agent":
            text = repair_khush_amdeed_as_intro_name(text)
            text = scrub_garbled_self_intro(text)
            text = repair_garbled_agent_opening(
                text, orig_norm, opening_slot=opening_slot
            )
            text = repair_garbled_agent_closing(
                text, orig_norm, closing_slot=closing_slot
            )
            # Mid-call Agent soup that is still unusable → [unclear] (all calls).
            # Never destroy digit dictation this way.
            if (
                not opening_slot
                and not closing_slot
                and not looks_like_digit_dictation(text)
                and not looks_like_digit_dictation(orig)
                and _is_garbage_opening(text)
                and not _GREETING_CUES_RE.search(text)
                and not _CLOSING_CUE_RE.search(text)
                and text.strip()
                not in {"جی", "جی جی", "ہاں", "ہاں جی", "ٹھیک ہے", "اوکے", "OK", "ok"}
            ):
                text = "[unclear]"
        return text

    def correct_turns(self, turns: list[dict]) -> list[dict]:
        if not turns:
            return []
        corrected: list[dict] = []
        batches = iter_batches_with_context(turns, self.max_turns, self.context_turns)
        first_agent_i = next(
            (i for i, t in enumerate(turns) if t.get("speaker") == "Agent"),
            None,
        )
        # Only the last Agent turn may get structure-only closing repair
        # (never the whole final LLM batch — that wiped process speech).
        agent_indices = [
            i for i, t in enumerate(turns) if t.get("speaker") == "Agent"
        ]
        closing_agent_ids = set(agent_indices[-1:]) if agent_indices else set()
        index_base = 0
        accepted_batches = 0
        rejected_batches = 0
        edited_turns = 0
        for bi, (before, batch, after) in enumerate(batches, 1):
            print(f"LLM dialogue batch {bi}/{len(batches)} ({len(batch)} turns)...")
            by_index = self._correct_batch_indexed(
                before, batch, after, index_base=index_base, batch_no=bi
            )
            if by_index is None:
                rejected_batches += 1
                print(
                    f"[warn] batch {bi}: rejected after retry. Keeping ASR text."
                )
                for offset, orig in enumerate(batch):
                    raw = (orig.get("text") or "").strip()
                    idx = index_base + offset
                    text = self._accept_turn_text(
                        raw,
                        raw,
                        speaker=orig.get("speaker"),
                        opening_slot=idx == first_agent_i,
                        closing_slot=idx in closing_agent_ids,
                    )
                    corrected.append(
                        {
                            "speaker": orig["speaker"],
                            "start": orig["start"],
                            "end": orig["end"],
                            "text": text,
                        }
                    )
            else:
                accepted_batches += 1
                changed = 0
                for offset, orig in enumerate(batch):
                    idx = index_base + offset
                    orig_text = (orig.get("text") or "").strip()
                    text = self._accept_turn_text(
                        orig_text,
                        by_index.get(idx, ""),
                        speaker=orig.get("speaker"),
                        opening_slot=idx == first_agent_i,
                        closing_slot=idx in closing_agent_ids,
                    )
                    if text != orig_text:
                        changed += 1
                        edited_turns += 1
                    corrected.append(
                        {
                            "speaker": orig["speaker"],
                            "start": orig["start"],
                            "end": orig["end"],
                            "text": text,
                        }
                    )
                print(f"[ok] batch {bi}: accepted ({changed}/{len(batch)} turns edited)")
            index_base += len(batch)
        total_b = accepted_batches + rejected_batches
        accept_pct = (100.0 * accepted_batches / total_b) if total_b else 100.0
        print(
            f"[llm-stats] batches accepted {accepted_batches}/{total_b} "
            f"({accept_pct:.0f}%) · turns edited {edited_turns}/{len(turns)}"
        )
        return order_turns_for_display(corrected)

    @staticmethod
    def _opening_batch(batch: list[dict]) -> bool:
        """True when any turn in the batch starts within the call-opening window."""
        for t in batch:
            try:
                if float(t.get("start", 9999)) <= OPENING_WINDOW_S:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    @staticmethod
    def _closing_batch(after: list[dict]) -> bool:
        """True for the last dialogue batch (no later context turns)."""
        return not after

    @staticmethod
    def _batch_repair_hint(batch: list[dict], after: list[dict]) -> str | None:
        hints: list[str] = []
        if TranscriptCorrector._opening_batch(batch):
            hints.append(OPENING_REPAIR_HINT)
        if TranscriptCorrector._closing_batch(after):
            hints.append(CLOSING_REPAIR_HINT)
        return "\n".join(hints) if hints else None

    def _correct_batch_indexed(
        self,
        before: list[dict],
        batch: list[dict],
        after: list[dict],
        *,
        index_base: int,
        batch_no: int,
    ) -> dict[int, str] | None:
        """Text-only JSON correction with one repair retry on bad shape."""
        n = len(batch)
        window_hint = self._batch_repair_hint(batch, after)
        raw = self._chat(
            self._build_user_prompt(
                before,
                batch,
                after,
                index_base=index_base,
                repair_hint=window_hint,
            )
        )
        parsed = parse_indexed_texts(raw, n)
        if parsed is not None and all(
            (index_base + i) in parsed for i in range(n)
        ):
            return parsed

        got = "unparseable"
        try:
            trial = json.loads(raw[raw.find("{") : raw.rfind("}") + 1]) if "{" in raw else None
            if isinstance(trial, dict) and isinstance(trial.get("turns"), list):
                got = str(len(trial["turns"]))
        except Exception:
            pass
        print(
            f"[warn] batch {batch_no}: bad JSON shape (got {got}, expected {n}). "
            f"Retrying once. Preview: {raw[:160]!r}"
        )
        shape_hint = (
            f"Your previous reply was invalid (got {got} turns, need exactly {n}). "
            f"Return ONLY valid JSON with exactly {n} objects and indices "
            f"{list(range(index_base, index_base + n))}."
        )
        retry_hint = f"{window_hint}\n{shape_hint}" if window_hint else shape_hint
        retry = self._chat(
            self._build_user_prompt(
                before,
                batch,
                after,
                index_base=index_base,
                repair_hint=retry_hint,
            )
        )
        parsed = parse_indexed_texts(retry, n)
        if parsed is not None and all(
            (index_base + i) in parsed for i in range(n)
        ):
            return parsed
        return None

    def recover_structured_values(
        self, source_turns: list[dict], corrected_turns: list[dict]
    ) -> tuple[list[dict], list[dict]]:
        """Second, focused pass for split CNIC/phone/date digit dictation."""
        if not source_turns or len(source_turns) != len(corrected_turns):
            return corrected_turns, []

        indexed = []
        for i, turn in enumerate(source_turns):
            review = format_turns_for_review([turn])
            review_body = review.split("\n", 1)[1] if "\n" in review else review
            indexed.append(
                f"TURN {i} | {turn['speaker']} [{_fmt(turn['start'])} – {_fmt(turn['end'])}]\n"
                f"{review_body}"
            )
        prompt = """Recover structured numeric values from this call transcript.

Find places where dialogue semantics show that a speaker is dictating a CNIC, ID,
phone number, date/year, reference number, or another digit-only field. Decode noisy
English/Urdu digit-name phonetics from the ASR. Use BOTH earlier questions and later
confirmations. Combine adjacent dictation turns mentally and enforce field constraints:
a Pakistani CNIC is exactly 13 digits, phone/ID fields are digit-only, and dates must be
plausible. This cross-turn constraint can disambiguate noisy syllables.

Return ONLY a JSON array. Include EVERY fragment of a structured value or none of them.
Use one stable group_id for fragments belonging to the same value. Allowed field_type
values are "cnic", "phone", and "year". Include an item only when the entire cited turn
is numeric dictation and confidence is at least 0.80:
[{"turn_index": 12, "digits": "1234", "confidence": 0.95,
  "field_type": "cnic", "group_id": "cnic_1",
  "reason": "part of 13-digit CNIC requested by Agent"}]

The digits must have direct phonetic support in that turn. Do not include ordinary
sentences containing an amount, timestamps, Agent acknowledgements, guesses, names, or
locations. A CNIC group must total exactly 13 digits, a Pakistani phone group 10–12
digits, and a year exactly 4 digits. Do not force an answer when evidence is insufficient.

TRANSCRIPT:
""" + "\n\n".join(indexed)

        print("LLM structured-value recovery...")
        raw = self._chat(prompt)
        proposals = _parse_json_array(raw)
        fixed = [dict(turn) for turn in corrected_turns]
        candidates: list[dict] = []
        seen: set[int] = set()
        for proposal in proposals:
            if not isinstance(proposal, dict):
                continue
            idx = proposal.get("turn_index")
            digits = str(proposal.get("digits", "")).strip().translate(_ARABIC_INDIC)
            try:
                confidence = float(proposal.get("confidence", 0))
            except (TypeError, ValueError):
                continue
            if (
                not isinstance(idx, int)
                or idx in seen
                or not 0 <= idx < len(source_turns)
                or confidence < 0.80
                or not _DIGITS_ONLY_RE.fullmatch(digits)
                or not _short_dictation_candidate(
                    str(source_turns[idx].get("text") or "")
                )
            ):
                continue
            field_type = str(proposal.get("field_type", "")).strip().lower()
            group_id = str(proposal.get("group_id", "")).strip()
            if field_type not in {"cnic", "phone", "year"} or not group_id:
                continue
            seen.add(idx)
            candidates.append(
                {
                    "turn_index": idx,
                    "digits": digits,
                    "confidence": round(confidence, 3),
                    "field_type": field_type,
                    "group_id": group_id,
                    "reason": str(proposal.get("reason", "")).strip(),
                }
            )

        groups: dict[tuple[str, str], list[dict]] = {}
        for item in candidates:
            key = (item["field_type"], item["group_id"])
            groups.setdefault(key, []).append(item)

        accepted: list[dict] = []
        for (field_type, _), items in groups.items():
            total_digits = sum(len(item["digits"]) for item in items)
            # Phone: accept partial 7–12 (ASR often drops a chunk) rather than
            # discarding a recoverable prefix entirely.
            valid_length = (
                (field_type == "cnic" and total_digits == 13)
                or (field_type == "phone" and 7 <= total_digits <= 12)
                or (field_type == "year" and total_digits == 4)
            )
            if not valid_length:
                continue
            for item in items:
                fixed[item["turn_index"]]["text"] = item["digits"]
                accepted.append(item)
        return fixed, accepted

    def correct_result(self, result: dict) -> dict:
        turns = result.get("turns") or result.get("segments") or []
        # Display Q→A before chunking so batches see Agent ask near its answer.
        source = order_turns_for_display(turns)
        self.prime_pii(source)
        fixed = self.correct_turns(source)
        structured: list[dict] = []
        if self.structured_recovery and self.pii_masking:
            print("LLM structured-value recovery: skipped (PII masking enabled)")
        elif self.structured_recovery:
            fixed, structured = self.recover_structured_values(source, fixed)
        else:
            print("LLM structured-value recovery: off (LLM_STRUCTURED_RECOVERY=false)")
        fixed = order_turns_for_display(fixed)
        out = dict(result)
        out["corrected_turns"] = fixed
        out["corrected_text"] = format_turns(fixed)
        out["structured_value_corrections"] = structured
        out["llm_model"] = self.model
        out["llm_backend"] = self.backend
        out["pii_masking"] = {"enabled": self.pii_masking, "masked": self.redactor.stats()}
        return out


# Back-compat alias
OllamaCorrector = TranscriptCorrector


def make_corrector(model: str | None = None) -> TranscriptCorrector:
    return TranscriptCorrector(model=model)


def write_corrected(
    out_stem: Path,
    result: dict,
    *,
    source_stem: str | None = None,
) -> None:
    """Write LLM dialogue to out_stem.txt / out_stem.json (root llm_output/).

    STT transcripts under stt_output/ are left untouched.
    """
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    text = result.get("corrected_text") or ""
    out_stem.with_suffix(".txt").write_text(
        text + ("\n" if text and not text.endswith("\n") else ""),
        encoding="utf-8",
    )
    payload = {
        "source_stem": source_stem or out_stem.name,
        "turns": result.get("corrected_turns") or [],
        "corrected_turns": result.get("corrected_turns") or [],
        "corrected_text": text,
        "llm_model": result.get("llm_model"),
        "llm_backend": result.get("llm_backend"),
        "structured_value_corrections": result.get("structured_value_corrections") or [],
        "file": result.get("file"),
        "duration_s": result.get("duration_s"),
        "engine": result.get("engine"),
        "model": result.get("model"),
    }
    out_stem.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def pending_llm_stems(
    src_txt_dir: Path,
    llm_txt_dir: Path,
    force: bool,
) -> list[Path]:
    """Return STT stems that still need LLM output under llm_txt_dir."""
    stems = []
    llm_txt_dir.mkdir(parents=True, exist_ok=True)
    for jf in sorted(src_txt_dir.glob("*.json")):
        if jf.name.endswith(".corrected.json"):
            continue
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[warn] skip LLM {jf.name}: {exc}")
            continue
        if not is_qoc_transcript(data):
            print(f"[warn] skip LLM {jf.name}: not a QOC stereo transcript (missing speaker turns)")
            continue
        stem = jf.with_suffix("")
        out_txt = llm_txt_dir / f"{stem.name}.txt"
        out_json = llm_txt_dir / f"{stem.name}.json"
        done = out_txt.exists() and out_json.exists()
        if force or not done:
            stems.append(stem)
    return stems
