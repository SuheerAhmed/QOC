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
1. Keep the EXACT same turns (same speakers and timestamps). You may REORDER turns for
   readable dialogue causality: every Agent request/question before the Customer answer
   it belongs to. Stereo ASR often starts the Customer channel slightly early, so clock
   order can show the answer before the ask — fix DISPLAY order; do not invent times.
   Do not place an ask before an unrelated earlier answer. Follow topic progression.
2. Reconstruct dialogue bidirectionally:
   - Use an Agent question to infer the type of the Customer answer.
   - Use a later Agent confirmation, repetition, or response to disambiguate the earlier
     Customer speech.
   - Likewise, use a clear Customer answer and surrounding Agent turns to repair a
     garbled Agent turn.
   Context constrains meaning; it is not permission to invent plausible dialogue.
   When ASR alternatives are supplied, compare them against both speakers and select
   the hearing best supported by the dialogue. Never copy ASR_ALTERNATIVES annotations.
3. Prefer the clearest intelligible Urdu consistent with the dialogue. Preserve already-
   clear speech; never degrade a clear turn to match a noisier reading. Strip ASR
   garbage: random Latin fragments, wrong-script punctuation, prompt echoes.
4. Numbers (CNIC / phone / dates / amounts):
   - Digits must have direct support in the transcript (spoken digit names, digit runs,
     or clear fragments). Never invent or pad missing digits.
   - Pakistani CNIC is exactly 13 digits. Prefer compact ASCII digits. If fragments
     across nearby turns sum cleanly to 13, you may note the field type via context;
     still never invent digits. Prefer a reading the Agent later echoes or confirms.
   - English digit names may appear as phonetic Urdu — decode semantically. Prefer a
     digit reading over letters for CNIC/phone. For a clear amount, numerals plus the
     spoken Urdu amount in parentheses is OK. Keep each real Customer repetition of a
     number; only collapse duplicate ASR renderings of the same utterance.
5. Prefer glossary spellings ONLY when the transcript supports them.
6. Names / places / facts: never invent. Prefer a value the Agent confirms. If still
   unintelligible after earlier and later context → exactly [unclear]. Keep short
   meaningful replies such as "جی".
7. Speakers: output Agent or Customer only. Keep mixed Urdu/English as spoken; do not
   translate ordinary dialogue.
8. Output ONLY the requested turns (same count), blank line between turns, exact format:

Agent [mm:ss.ss – mm:ss.ss]
text…

Customer [mm:ss.ss – mm:ss.ss]
text…
"""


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


def _http_json(
    url: str,
    payload: dict,
    headers: dict,
    timeout: int = 180,
    retries: int = 3,
) -> dict:
    """POST JSON with short retries for flaky OpenRouter connections."""
    import time

    body = json.dumps(payload).encode("utf-8")
    last_exc: BaseException | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            # Retry rate-limits / upstream blips; fail fast on 4xx like bad model id.
            if exc.code in {408, 429, 500, 502, 503, 504} and attempt < retries:
                wait = 8 * attempt if exc.code == 429 else 2 * attempt
                print(f"[warn] LLM HTTP {exc.code}; retry {attempt}/{retries} in {wait}s…")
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
        self.max_turns = max_turns if max_turns is not None else _env_int("LLM_CHUNK_TURNS", 16)
        self.context_turns = (
            context_turns if context_turns is not None else _env_int("LLM_CONTEXT_TURNS", 4)
        )
        self.max_output_tokens = _env_int("LLM_MAX_OUTPUT_TOKENS", 4000)
        self.structured_recovery = _env_bool("LLM_STRUCTURED_RECOVERY", False)
        self.temperature = temperature

        if self.backend == "openrouter":
            self.api_base = _env("LLM_API_BASE", "https://openrouter.ai/api/v1").rstrip("/")
            self.model = model or _env("LLM_MODEL", OPENROUTER_QWEN_FAST)
            self.api_key = _env("LLM_API_KEY", "") or _env("OPENROUTER_API_KEY", "")
            if not self.api_key:
                raise RuntimeError(
                    "Cloud LLM needs LLM_API_KEY (or OPENROUTER_API_KEY) in .env. "
                    "Get a key at https://openrouter.ai/keys"
                )
            print(f"LLM corrector [openrouter] ({self.model}) @ {self.api_base}")
        elif self.backend == "openai":
            self.api_base = _env("LLM_API_BASE", "https://api.openai.com/v1").rstrip("/")
            self.model = model or _env("LLM_MODEL", "gpt-4o-mini")
            self.api_key = _env("LLM_API_KEY", "") or _env("OPENAI_API_KEY", "")
            if not self.api_key:
                raise RuntimeError("Cloud LLM needs LLM_API_KEY or OPENAI_API_KEY in .env")
            print(f"LLM corrector [openai] ({self.model}) @ {self.api_base}")
        else:
            self.host = _env("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            self.model = model or _env("LLM_MODEL", "qwen3:30b-a3b-instruct-2507-q4_K_M")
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
        payload = {
            "model": self.model,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_output_tokens,
            },
            "messages": messages,
        }
        try:
            data = _http_json(
                f"{self.host}/api/chat",
                payload,
                {"Content-Type": "application/json"},
            )
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host}. Install from https://ollama.com "
                f"then run: ollama pull {self.model}\n({exc})"
            ) from exc
        return ((data.get("message") or {}).get("content") or "").strip()

    def _chat_openai(self, messages: list[dict]) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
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
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty LLM response: {data!r}"[:400])
        choice = choices[0]
        finish = choice.get("finish_reason") or choice.get("native_finish_reason")
        if finish and finish not in {"stop", "end_turn", "STOP"}:
            print(f"[warn] LLM finish_reason={finish!r} (reply may be truncated; raise LLM_MAX_OUTPUT_TOKENS)")
        return ((choice.get("message") or {}).get("content") or "").strip()

    def _build_user_prompt(
        self, before: list[dict], batch: list[dict], after: list[dict]
    ) -> str:
        parts = [
            f"Glossary (prefer these spellings when ASR clearly meant them):\n{self.glossary}",
            "",
            "Use both speakers and BOTH sides of each turn. A later reply/confirmation can "
            "resolve earlier ASR, and an earlier question constrains the answer. Preserve "
            "clear text; repair only what the evidence supports. Prefer Agent→Customer "
            "display order for each exchange. Never invent digits, names, or facts.",
            "",
        ]
        if before:
            parts.append(
                "EARLIER CONTEXT (reference only — do NOT output):\n\n"
                + format_turns_for_review(before)
            )
            parts.append("")
        parts.append(
            f"CORRECT and output EXACTLY these {len(batch)} turn(s) "
            f"(same speakers + timestamps; reorder only for Agent-ask → Customer-answer "
            f"display causality when stereo clock order is inverted):\n\n"
            f"{format_turns_for_review(batch)}"
        )
        if after:
            parts.extend(
                [
                    "",
                    "LATER CONTEXT (reference only — do NOT output):\n\n"
                    + format_turns_for_review(after),
                ]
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

    def _accept_turn_text(self, original: str, proposed: str) -> str:
        """Keep ASR when LLM invents glossary paste or empties a turn."""
        orig = (original or "").strip()
        text = (proposed or "").strip() or orig
        text = normalize_digit_spans(text)
        if self._is_glossary_dump(text) and not self._is_glossary_dump(orig):
            return normalize_digit_spans(orig)
        return text

    def correct_turns(self, turns: list[dict]) -> list[dict]:
        if not turns:
            return []
        corrected: list[dict] = []
        batches = iter_batches_with_context(turns, self.max_turns, self.context_turns)
        for bi, (before, batch, after) in enumerate(batches, 1):
            print(f"LLM dialogue batch {bi}/{len(batches)} ({len(batch)} turns)...")
            raw = self._chat(self._build_user_prompt(before, batch, after))
            parsed = parse_turns(raw)
            aligned = self._align_batch(batch, parsed)
            if aligned is None:
                speakers_ok = [
                    (p.get("speaker"), o.get("speaker"))
                    for o, p in zip(batch, parsed)
                ] if len(parsed) == len(batch) else []
                print(
                    f"[warn] batch {bi}: rejected LLM reply "
                    f"(got {len(parsed)} turns, expected {len(batch)}"
                    f"{f', speakers={speakers_ok[:3]}…' if speakers_ok else ''}). "
                    f"Keeping ASR text. Preview: {raw[:180]!r}"
                )
                # keep originals; still apply deterministic digit cleanup
                for orig in batch:
                    corrected.append(
                        {
                            "speaker": orig["speaker"],
                            "start": orig["start"],
                            "end": orig["end"],
                            "text": normalize_digit_spans((orig.get("text") or "").strip()),
                        }
                    )
                continue
            changed = 0
            for orig, new in aligned:
                orig_text = (orig.get("text") or "").strip()
                text = self._accept_turn_text(orig_text, new.get("text") or "")
                if text != orig_text:
                    changed += 1
                corrected.append(
                    {
                        "speaker": orig["speaker"],
                        "start": orig["start"],
                        "end": orig["end"],
                        "text": text,
                    }
                )
            print(f"[ok] batch {bi}: accepted ({changed}/{len(batch)} turns edited)")
        return order_turns_for_display(corrected)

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
            valid_length = (
                (field_type == "cnic" and total_digits == 13)
                or (field_type == "phone" and 10 <= total_digits <= 12)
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
        fixed = self.correct_turns(source)
        structured: list[dict] = []
        if self.structured_recovery:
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
