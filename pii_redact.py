"""Local PII masking for text sent to LLMs (cloud or Ollama).

Outgoing prompts get typed tokens (``[[CNIC_1]]``, ``[[PHONE_1]]``, ...) and
replies are unmasked locally. One ``Redactor`` per call/job keeps tokens stable
across correction and scoring batches.
"""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

_DIGIT = "0-9٠-٩۰-۹"
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Turn headers / evidence timestamps (mm:ss or mm:ss.cc) are not PII.
_TIMESTAMP_RE = re.compile(rf"(?<![{_DIGIT}])\d{{1,2}}:\d{{2}}(?:\.\d{{1,2}})?(?![{_DIGIT}])")

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IBAN_RE = re.compile(r"\bPK\d{2}\s?[A-Z]{4}(?:\s?[0-9]){16}\b", re.IGNORECASE)
# Digit runs with optional single space / hyphen separators (spoken dictation).
_DIGIT_RUN_RE = re.compile(
    rf"(?<![{_DIGIT}])\+?[{_DIGIT}](?:[ \-]?[{_DIGIT}])+(?![{_DIGIT}])"
)
MIN_MASK_DIGITS = 4

# Spoken digit names as ASR writes them (English + Urdu script).
_SPOKEN_DIGITS = {
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "زیرو", "صفر", "ون", "وان", "ٹو", "تری", "تھری", "فور", "فار", "فائیو", "فایو",
    "پائیو", "پایو", "پائو", "سکس", "سیکس", "ٹیک", "سیون", "ایٹ", "ایت", "نائن", "ناین",
    "ایک", "دو", "تین", "چار", "پانچ", "چھ", "سات", "آٹھ", "نو",
}
_WORD_RE = re.compile(rf"[A-Za-z؀-ۿ{_DIGIT}]+")
MIN_SPOKEN_RUN = 3

# Self-stated names: "میرا نام X ہے" / "my name is X".
_NAME_RE = re.compile(
    r"(?P<lead>(?:میرا|مرا|ہمارا)\s+نام\s+|my\s+name\s+is\s+|name\s+is\s+)"
    r"(?P<name>[A-Za-z؀-ۿ]+(?:\s+[A-Za-z؀-ۿ]+){0,2}?)"
    r"(?=\s*(?:ہے|ہیں|hai|hy|[.,،۔!?]|$))",
    re.IGNORECASE | re.MULTILINE,
)
_NAME_STOP = {"کیا", "kya", "what", "ہے", "[unclear]"}
# Honorifics / relations that appear inside names but are not identifying alone.
_NAME_PART_STOP = {
    "محمد", "muhammad", "mohammad", "بی", "بیگم", "صاحب", "صاحبہ", "سر", "میڈم",
    "bibi", "begum", "sahib", "sir", "madam", "mr", "mrs", "ms", "خان", "khan",
    # relations: needed to score verification ("mother's name asked")
    "والدہ", "والد", "والده", "ماں", "باپ", "شوہر", "بیوی", "بھائی", "بہن", "بیٹا", "بیٹی",
    "mother", "father", "husband", "wife", "brother", "sister", "son", "daughter",
}
# Everyday call words that fuzzy-match names (شکریہ ≈ شکیلہ) but carry scoring signal.
_VARIANT_STOP = {
    "شکریہ", "شکریا", "ٹھیک", "بلکل", "بالکل", "اچھا", "اکاؤنٹ", "کارڈ", "نمبر", "شناختی",
    "تاریخ", "پیدائش", "ویریفیکیشن", "معذرت", "مہربانی", "السلام", "علیکم", "حافظ", "اللہ",
    "بینک", "والٹ", "کلوز", "ریکویسٹ", "شکایت", "تفصیل", "تصدیق",
}
# Everyday Urdu/English words a real name never consists of. The local detector
# hallucinates these on garbled ASR; masking them would gut the scoring text.
_COMMON_WORDS = {
    # verbs / auxiliaries
    "ہے", "ہیں", "ہوں", "ہو", "تھا", "تھی", "تھے", "ہوا", "ہوئی", "ہوئے", "گا", "گی", "گے",
    "کر", "کرنا", "کریں", "کرو", "کرتے", "کرتی", "کیا", "کیے", "دیں", "دے", "دو", "لیں", "لے",
    "جانا", "جائے", "آنا", "آئے", "آ", "رہا", "رہی", "رہے", "چاہ", "چاہتے", "چاہتی", "چاہیے",
    "بتائیں", "بتائیے", "بتا", "سکتا", "سکتی", "سکتے", "ملا", "ملے", "گیا", "گئی", "گئے",
    # pronouns / particles / postpositions
    "میں", "میرا", "میری", "میرے", "ہم", "ہمارا", "آپ", "آپکا", "آپ کا", "وہ", "یہ", "اس", "ان",
    "جو", "کو", "کا", "کی", "کے", "سے", "نے", "پر", "اور", "یا", "بھی", "ہی", "تو", "نہ",
    "نہیں", "جی", "ہاں", "کب", "کیوں", "کہاں", "کیسے", "کون", "والا", "والی", "والے", "ساتھ",
    "ابھی", "پھر", "بس", "اب", "یہاں", "وہاں", "ادھر", "اچھا", "ٹھیک", "بات", "نام",
    "داخل", "کوڈ", "کال", "پیسے", "رقم", "قسط", "لوگ", "گھر", "کام", "دن", "وقت", "پتا", "پتہ",
    # numbers (spoken digits are handled by digit masking, not names)
    "ایک", "تین", "چار", "پانچ", "چھ", "سات", "آٹھ", "نو", "دس", "سو", "ہزار", "لاکھ",
    "زیرو", "صفر", "ون", "ٹو", "تھری", "فور", "فائیو", "سکس", "سیون", "ایٹ", "نائن",
    # religious / greeting formulae
    "اللہ", "رسول", "علیہ", "صلی", "وسلم", "السلام", "علیکم", "وعلیکم", "حافظ", "انشاءاللہ",
    "yes", "no", "ok", "the", "and", "is", "sir", "madam",
} | _VARIANT_STOP | _NAME_STOP
NAME_MAX_WORDS = 3
# Near-spelling match threshold for ASR variants of a detected name part.
NAME_VARIANT_RATIO = 0.8
NAME_VARIANT_MIN_LEN = 4

_TOKEN_RE = re.compile(r"\[{1,2}\s*([A-Z]+)_(\d+)\s*\]{1,2}")

SYSTEM_NOTE = (
    "\n\nPrivacy: customer identifiers are masked as tokens like [[CNIC_1]], [[PHONE_1]], "
    "[[NUM_1]], [[NAME_1]], [[EMAIL_1]], [[IBAN_1]]. Treat a token as the real value "
    "(e.g. [[CNIC_1]] means a CNIC was given). Copy tokens verbatim; never split, "
    "renumber, or guess what is behind them."
)


def _letters(n: int) -> str:
    """Digit-free placeholder index so protected spans never look like digit runs."""
    s = ""
    while True:
        n, r = divmod(n, 26)
        s = chr(97 + r) + s
        if n == 0:
            return s
        n -= 1


def _from_letters(s: str) -> int:
    n = 0
    for ch in s:
        n = n * 26 + (ord(ch) - 96)
    return n - 1


def _plausible_name(name: str) -> bool:
    if not name or "[[" in name or re.search(r"[0-9٠-٩۰-۹]", name):
        return False
    words = name.lower().split(" ")
    if len(words) > NAME_MAX_WORDS:
        return False
    if any(w in _COMMON_WORDS for w in words):
        return False
    return not all(w in _NAME_PART_STOP for w in words)


def _digit_kind(digits: str) -> str:
    if len(digits) == 13:
        return "CNIC"
    if (len(digits) == 11 and digits.startswith("03")) or (
        len(digits) == 12 and digits.startswith("923")
    ):
        return "PHONE"
    if len(digits) in (15, 16, 19):
        return "CARD"
    return "NUM"


class Redactor:
    def __init__(self, *, mask_names: bool = True):
        self.mask_names = mask_names
        self._by_value: dict[tuple[str, str], str] = {}
        self._by_token: dict[str, str] = {}
        self._counts: Counter[str] = Counter()
        self._names: set[str] = set()
        self._name_re: re.Pattern[str] | None = None

    def add_names(self, names: list[str]) -> None:
        """Register person names found locally; full names and their parts get masked."""
        for raw in names:
            name = re.sub(r"\s+", " ", str(raw or "")).strip(" .,،۔\"'")
            if not _plausible_name(name):
                # Detector returned a phrase: keep its name-like words, drop everyday ones.
                if name and "[[" not in name:
                    self._names.update(
                        w
                        for w in name.split(" ")
                        if len(w) >= 3
                        and w.lower() not in _COMMON_WORDS
                        and w.lower() not in _NAME_PART_STOP
                        and not re.search(r"[0-9٠-٩۰-۹]", w)
                    )
                continue
            self._names.add(name)
            parts = name.split(" ")
            if len(parts) > 1:
                self._names.update(p for p in parts if len(p) >= 3 and p.lower() not in _NAME_PART_STOP)
        if self._names:
            alts = "|".join(re.escape(n) for n in sorted(self._names, key=len, reverse=True))
            self._name_re = re.compile(rf"(?<!\w)(?:{alts})(?!\w)", re.IGNORECASE)

    def add_name_variants(self, text: str) -> list[str]:
        """Register transcript words that are near-spellings of a known name part."""
        known = [n for n in self._names if " " not in n and len(n) >= NAME_VARIANT_MIN_LEN - 1]
        if not known:
            return []
        variants: set[str] = set()
        for word in set(re.findall(r"[A-Za-z؀-ۿ]+", text or "")):
            low = word.lower()
            if (
                low in self._names
                or len(word) < NAME_VARIANT_MIN_LEN
                or low in _NAME_PART_STOP
                or low in _COMMON_WORDS
            ):
                continue
            if any(SequenceMatcher(None, low, k.lower()).ratio() >= NAME_VARIANT_RATIO for k in known):
                variants.add(word)
        if variants:
            self.add_names(sorted(variants))
        return sorted(variants)

    @property
    def names(self) -> list[str]:
        return sorted(self._names)

    def _token(self, kind: str, key: str, original: str) -> str:
        found = self._by_value.get((kind, key))
        if found:
            return found
        self._counts[kind] += 1
        token = f"[[{kind}_{self._counts[kind]}]]"
        self._by_value[(kind, key)] = token
        self._by_token[token] = original
        return token

    def mask(self, text: str) -> str:
        if not text:
            return text
        protected: list[str] = []

        def protect(m: re.Match[str]) -> str:
            protected.append(m.group(0))
            return f"\x00{_letters(len(protected) - 1)}\x00"

        out = _TIMESTAMP_RE.sub(protect, text)
        out = _EMAIL_RE.sub(lambda m: self._token("EMAIL", m.group(0).lower(), m.group(0)), out)
        out = _IBAN_RE.sub(
            lambda m: self._token("IBAN", re.sub(r"\s", "", m.group(0)).upper(), m.group(0)), out
        )
        out = _DIGIT_RUN_RE.sub(self._mask_digit_run, out)
        out = self._mask_spoken_runs(out)
        if self.mask_names:
            if self._name_re is not None:
                out = self._name_re.sub(
                    lambda m: self._token("NAME", m.group(0).lower(), m.group(0)), out
                )
            out = _NAME_RE.sub(self._mask_name, out)
        return re.sub(r"\x00([a-z]+)\x00", lambda m: protected[_from_letters(m.group(1))], out)

    def _mask_digit_run(self, m: re.Match[str]) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw.translate(_ARABIC_INDIC))
        if len(digits) < MIN_MASK_DIGITS:
            return raw
        if digits.startswith("92") and len(digits) == 12:
            key = "0" + digits[2:]
        else:
            key = digits
        return self._token(_digit_kind(digits), key, raw)

    def _mask_spoken_runs(self, text: str) -> str:
        words = list(_WORD_RE.finditer(text))
        spans: list[tuple[int, int]] = []
        i = 0
        while i < len(words):
            j = i
            while j < len(words) and words[j].group(0).lower() in _SPOKEN_DIGITS:
                if j > i and not re.fullmatch(r"[\s,،\-]*", text[words[j - 1].end() : words[j].start()]):
                    break
                j += 1
            if j - i >= MIN_SPOKEN_RUN:
                spans.append((words[i].start(), words[j - 1].end()))
                i = j
            else:
                i += 1
        for start, end in reversed(spans):
            raw = text[start:end]
            text = text[:start] + self._token("NUM", re.sub(r"\s+", " ", raw), raw) + text[end:]
        return text

    def _mask_name(self, m: re.Match[str]) -> str:
        name = m.group("name").strip()
        if not name or name.lower() in _NAME_STOP or "[[" in name:
            return m.group(0)
        return m.group("lead") + self._token("NAME", name.lower(), name)

    def unmask(self, text: str) -> str:
        if not text or not self._by_token:
            return text

        def repl(m: re.Match[str]) -> str:
            token = f"[[{m.group(1)}_{m.group(2)}]]"
            return self._by_token.get(token, m.group(0))

        return _TOKEN_RE.sub(repl, text)

    def mask_messages(self, messages: list[dict]) -> list[dict]:
        """Mask user/assistant content; static system prompts get the token note."""
        out = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, str):
                out.append(dict(msg))
            elif msg.get("role") == "system":
                out.append({**msg, "content": content + SYSTEM_NOTE})
            else:
                out.append({**msg, "content": self.mask(content)})
        return out

    def stats(self) -> dict[str, int]:
        return dict(self._counts)


_DISPLAY_LABEL = {
    "CARD": "[card]",
    "CNIC": "[id]",
    "PHONE": "[phone]",
    "NUM": "[number]",
    "EMAIL": "[email]",
    "IBAN": "[account]",
    "NAME": "[name]",
}


def hide_sensitive(text: str) -> str:
    """Replace card numbers and other sensitive values with a short label.

    The saved transcript is unchanged. This is only for text a person is about to see.
    """
    if not text or text.startswith("enc1:"):
        return text
    masked = Redactor(mask_names=False).mask(text)
    return _TOKEN_RE.sub(lambda m: _DISPLAY_LABEL.get(m.group(1), "[hidden]"), masked)
