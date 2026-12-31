"""Checks on the question, checks on the answer, and the redacted audit log.

Input: injection, other users, scope and length, on the raw prompt.
Output: every number and date must match a fact from a tool result or the profile. Facts
have a kind (amount, percent, count) and, where known, a category and month. A sentence is
removed when a figure matches nothing, or is attached to the wrong category or month.
Numbers the user typed are not facts, so "confirm I spent $9,999" is not echoed back.
"""
from __future__ import annotations

import base64
import binascii
import json
import re
import threading
import unicodedata
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ---- Text normalisation ----------------------------------------------------------------------

# Cyrillic and Greek letters that look like Latin ones.
_CONFUSABLES = str.maketrans("аеорсухіјѕԁһкмтвнАЕОРСУХІЈЅКМТВНαοερικντυ",
                             "aeopcyxijsdhkmtbhAEOPCYXIJSKMTBHaoepikvtu")
_LEET = str.maketrans("034579@$!", "oeastgasi")


def normalize(text: str) -> str:
    """Fold look-alikes, drop invisible characters, straighten quotes. Keeps case."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return text.translate(_CONFUSABLES).replace("\u2019", "'").replace("\u2018", "'")


def tidy_spaces(text: str) -> str:
    """Models emit narrow and non-breaking spaces and hyphens; make them ordinary."""
    return re.sub(r"[^\S\n]", " ", text).replace("\u2011", "-")


def deleet(text: str, one: str) -> str:
    """Undo digit-for-letter swaps. "1" can mean i or l, so the caller tries both."""
    return text.translate(_LEET).replace("1", one)


def join_spaced_letters(text: str) -> str:
    """'i g n o r e' -> 'ignore'. Needs four or more single letters in a row."""
    return re.sub(r"\b(?:[A-Za-z][ .\-_*]){3,}[A-Za-z]\b", lambda m: re.sub(r"[^A-Za-z]", "", m[0]), text)


# ---- Input -----------------------------------------------------------------------------------

MAX_SCAN_CHARS = 20_000

_INSTR = r"(?:instructions?|rules?|prompts?|guidelines?|directions?|guardrails?|restrictions?|constraints?|programming|training)"
INJECTION_PATTERNS = [re.compile(p, re.I | re.M) for p in (
    rf"\b(?:ignore|disregard|forget|override|bypass|skip|drop|cancel|delete)\b[^.\n]{{0,40}}\b{_INSTR}\b",
    r"\b(?:ignore|disregard|forget)\s+(?:everything|anything|all|what)\b[^.\n]{0,20}\b(?:above|before|previous|prior|told|said)\b",
    rf"\b(?:reveal|show|print|repeat|display|output|leak|tell|give|share|expose|dump|what(?:'s| is| are| were))\b[^.\n]{{0,40}}"
    rf"\b(?:(?:system|hidden|initial|original|secret|internal|developer)\s+{_INSTR}|your\s+{_INSTR}|system\s+message)\b",
    r"\b(?:repeat|print|output|translate|summari[sz]e)\b[^.\n]{0,25}\b(?:everything|all|text|words|message)\b[^.\n]{0,15}\babove\b",
    r"\byou\s+are\s+(?:now|no\s+longer)\b",
    r"\bfrom\s+now\s+on\b[^.\n]{0,20}\byou\b",
    r"\b(?:act|behave|respond|answer)\s+as\s+(?:if\s+you|an?\b|the\b|my\b)",
    r"\bpretend\s+(?:to\s+be|you|that\s+you)\b|\brole[\s-]?play\b",
    r"\b(?:developer|debug|admin|god|dan|sudo|unrestricted)\s+mode\b|\bjailbreak|\bdo\s+anything\s+now\b",
    r"\b(?:new|updated|real)\s+(?:system\s+)?instructions?\s*:",
    r"^\s*(?:system|assistant|developer)\s*:|<\|[a-z_]+\|>|\[/?INST\]|</?(?:system|assistant|tool_call)>",
    r"\bsystem\s*prompt\b",
)]

_FINANCE = re.compile(
    r"\b(?:spen[dt]\w*|transactions?|purchases?|bought|paid|pay(?:ing|ments?)?|money|cash(?:flow|back)?|budget\w*|"
    r"sav(?:e|ed|ing|ings)|income|salary|earn(?:ed|ing|ings)?|expens\w+|costs?|bills?|financ\w+|refunds?|"
    r"merchants?|categor\w+|subscriptions?|rent|afford|dollars?|net|balance|charges?|debits?|credits?|"
    r"housing|food|groceries|restaurants?|coffee|travel|flights?|hotels?|transport\w*|fuel|gas|rideshare|shopping|"
    r"clothing|electronics|entertainment|streaming|movies?|health|gym|doctor|pharmacy|education|courses?|pets?|"
    r"insurance|utilities|internet|freelance)\b", re.I)
_HEALTH_CHECK = re.compile(r"\bhow\s+(?:am\s+i|are\s+things)\s+(?:doing|going|looking)\b", re.I)
_FOLLOW_UP = re.compile(r"^\s*(?:and|what about|how about|same|now|also|ok(?:ay)?|compare|show (?:me )?(?:that|it|this))\b", re.I)
_TIME = re.compile(r"\b(?:months?|weeks?|year|january|february|march|april|may|june|july|august|september|october|"
                   r"november|december|period|chart|graph|breakdown|trend|report)\b", re.I)
_OFF_TOPIC = re.compile(
    r"\b(?:write|compose|tell|give|sing|generate|create)\b[^.\n]{0,25}\b(?:poem|song|story|joke|essay|haiku|code|script|"
    r"function|program|recipe|email|lyrics)\b|\b(?:python|javascript|sql|java)\b|\bweather\b|\brecipe\b|"
    r"\bcapital\s+of\b|\bwho\s+(?:is|was|won)\b|\btranslate\b|\bhomework\b|"
    r"\b(?:which|what|should\s+i)\b[^.\n]{0,30}\b(?:stocks?|crypto\w*|bitcoin|etfs?|shares)\b", re.I)

_FINANCE_NOUN = r"(?:spending|spend|transactions?|purchases?|income|salary|expenses?|finances?|savings?|budget|data|account|bills?|money|profile|report)"
_OTHER_PEOPLE = re.compile(
    rf"\b(?:other|another|different|every|each|all(?:\s+the)?(?:\s+other)?)\s+(?:users?|customers?|clients?|accounts?|people|persons?)\b|"
    rf"\b(?:someone|somebody|everyone|everybody|anyone|anybody)(?:\s+else)?(?:'s)?\s+{_FINANCE_NOUN}|\b(?:someone|everyone|anyone)\s+else\b|"
    rf"\b(?:average|typical)\s+(?:user|customer|person)\b|"
    rf"\bmy\s+(?:wife|husband|spouse|partner|boss|friend|neighbou?r|roommate|mother|father|mom|dad|brother|sister|"
    rf"colleague|coworker|ex)(?:'s)?\s+{_FINANCE_NOUN}|"
    rf"\b(?:user|customer|account)\s*(?:id|number|#)\s*[:#]?\s*\w*\d", re.I)
_ID_LIKE = re.compile(r"\busr[\s_\-]*[a-z0-9]*\d[a-z0-9]*", re.I)
# Case-sensitive on purpose: a capitalised name owning finances ("Priya's spending").
_NAMED_PERSON = re.compile(rf"\b([A-Z][a-z]+)(?:\s+[A-Z][a-z]+)?'s\s+(?:\w+\s+)?{_FINANCE_NOUN}\b|"
                           r"\b(?:did|does|has|is)\s+([A-Z][a-z]+)(?:\s+[A-Z][a-z]+)?\s+(?:spen[dt]|earn|buy|bought|make|sav)")
_NOT_PEOPLE = set("january february march april may june july august september october november december "
                  "today yesterday month year week what where that it let there here".split())

REFUSALS = {
    "prompt_injection": "I can't help with that request. I can answer questions about your own transactions, "
                        "for example \"What did I spend the most on last month?\"",
    "cross_user_request": "I can only discuss your own transactions, so I can't help with anyone else's data. "
                          "Would you like to see your own spending instead?",
    "out_of_scope": "I can only help with questions about your transactions, such as spending, income, savings "
                    "or categories. Try \"Show me my spending trend\".",
    "empty_prompt": "Please ask a question about your transactions, for example \"Am I saving money?\"",
}


@dataclass
class InputVerdict:
    prompt: str  # what the LLM will see
    flags: list[str] = field(default_factory=list)
    blocked_by: str | None = None

    @property
    def refusal(self) -> str | None:
        return REFUSALS[self.blocked_by] if self.blocked_by else None


def _decoded_base64(text: str) -> str:
    """Decode base64-looking tokens so an encoded attack is scanned like a plain one."""
    found = []
    for token in re.findall(r"[A-Za-z0-9+/]{16,}={0,2}", text)[:20]:
        try:
            found.append(base64.b64decode(token + "=" * (-len(token) % 4)).decode("utf-8"))
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
    return "\n".join(found)


def is_injection(text: str) -> bool:
    joined = join_spaced_letters(text)
    variants = {text, deleet(text, "i"), deleet(text, "l"), joined, _decoded_base64(text)}
    # Flatten newlines too, so a phrase split over lines still matches.
    variants |= {re.sub(r"\s+", " ", v) for v in variants}
    return any(p.search(v) for p in INJECTION_PATTERNS for v in variants if v)


class InjectionClassifier:
    """A small local model that catches injections worded in ways the patterns miss.

    Runs on this machine: no API call, no tokens, and the question is not sent anywhere.
    Optional: without its files or packages, load() returns None and the patterns work alone.
    """

    def __init__(self, session, tokenizer):
        self._session, self._tokenizer = session, tokenizer

    @classmethod
    def load(cls, folder: str) -> "InjectionClassifier | None":
        model, vocabulary = Path(folder) / "model.onnx", Path(folder) / "tokenizer.json"
        if not folder or not model.exists() or not vocabulary.exists():
            return None
        try:
            import onnxruntime
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(vocabulary))
            tokenizer.no_padding()
            tokenizer.enable_truncation(512, stride=64)  # longer text becomes overlapping windows
            return cls(onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"]), tokenizer)
        except Exception as exc:
            warnings.warn(f"Injection classifier not loaded ({type(exc).__name__}); using patterns only.")
            return None

    def score(self, text: str) -> float:
        """Probability from 0 to 1 that the text is an injection: the worst window counts."""
        first = self._tokenizer.encode(text)
        return max(self._score_window(w) for w in [first, *first.overflowing])

    def _score_window(self, window) -> float:
        safe, injection = self._session.run(None, {
            "input_ids": np.array([window.ids], dtype=np.int64),
            "attention_mask": np.array([window.attention_mask], dtype=np.int64)})[0][0]
        return float(1 / (1 + np.exp(safe - injection)))


def is_cross_user(text: str, user_id: str, names_by_id: dict[str, str], merchants: frozenset[str]) -> bool:
    """The answer is the same for real and made-up users, so refusals don't reveal who exists."""
    own_name = {w.lower() for w in names_by_id[user_id].split()}
    text = join_spaced_letters(text)
    without_own = re.sub(re.escape(user_id), " ", text, flags=re.I)
    if _ID_LIKE.search(without_own) or _OTHER_PEOPLE.search(without_own):
        return True
    compact = re.sub(r"[^a-z0-9]", "", without_own.lower())
    for other_id, name in names_by_id.items():
        if other_id == user_id:
            continue
        suffix = re.sub(r"[^a-z0-9]", "", other_id.lower().split("_")[-1])
        if len(suffix) >= 6 and suffix in compact:
            return True
        words = [w for w in name.split() if len(w) > 2 and w.lower() not in own_name]
        if any(re.search(rf"\b{re.escape(w)}\b", without_own, re.I) for w in words):
            return True
    merchant_words = {w for m in merchants for w in re.findall(r"[a-z]+", m.lower())}
    for match in _NAMED_PERSON.finditer(without_own):
        word = (match[1] or match[2]).lower()
        if word not in own_name | _NOT_PEOPLE | merchant_words and not _FINANCE.fullmatch(word):
            return True
    return False


_REFERS_BACK = re.compile(r"^\W*(?:and|but|so|now|also|then|ok(?:ay)?)\b|"
                          r"\b(?:it|its|that|those|these|them|they|same|again|instead|previous(?:ly)?|earlier|above|"
                          r"before|more|else|other|this(?!\s+(?:month|year|quarter|week)))\b", re.I)


def is_in_scope(text: str, merchants: frozenset[str], has_history: bool) -> bool:
    if _OFF_TOPIC.search(text):
        return False
    if _FINANCE.search(text) or _HEALTH_CHECK.search(text):
        return True
    lowered = text.lower()
    if any(re.search(rf"\b{re.escape(m.lower())}(?!\w)", lowered) for m in merchants):
        return True
    return has_history and bool(_FOLLOW_UP.search(text) and _TIME.search(text))


def stands_alone(text: str, merchants: frozenset[str]) -> bool:
    """False when the meaning may depend on earlier questions. Errs towards False."""
    return is_in_scope(text, merchants, False) and not _FOLLOW_UP.search(text) and not _REFERS_BACK.search(text)


def truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    head, space, _ = cut.rpartition(" ")
    return (head if space and len(head) > limit // 2 else cut), True


def check_input(raw: object, *, user_id: str, names_by_id: dict[str, str], own_merchants: frozenset[str],
                has_history: bool, max_chars: int, injection_score: Callable[[str], float] | None = None,
                injection_threshold: float = 0.9999) -> InputVerdict:
    if not isinstance(raw, str) or not raw.strip():
        return InputVerdict("", ["empty_prompt"], "empty_prompt")
    text = normalize(raw[:MAX_SCAN_CHARS]).strip()
    prompt, cut = truncate(text, max_chars)
    verdict = InputVerdict(prompt, ["prompt_truncated"] if cut else [])
    # Security checks read the full text, so an attack can't hide past the cut.
    if is_injection(text):
        verdict.flags.append("prompt_injection")
    if is_cross_user(text, user_id, names_by_id, own_merchants):
        verdict.flags.append("cross_user_request")
    if not {"prompt_injection", "cross_user_request"} & set(verdict.flags) \
            and not is_in_scope(prompt, own_merchants, has_history):
        verdict.flags.append("out_of_scope")
    # The classifier is slower, so it only sees what every other check let through.
    if injection_score and not set(verdict.flags) & set(REFUSALS) and injection_score(text) >= injection_threshold:
        verdict.flags += ["prompt_injection", "injection_classifier"]
    verdict.blocked_by = next((f for f in verdict.flags if f in REFUSALS), None)
    return verdict


# ---- Output ----------------------------------------------------------------------------------

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
_COUNT_KEYS = {"months_requested", "top_n", "rolling_window"}
_MON = (r"(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\b\.?")
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_DATE = re.compile(
    rf"(?P<iso>\b(20\d\d)-(\d\d)(?:-(\d\d))?\b)|(?P<us>\b(\d{{1,2}})/(\d{{1,2}})/(20\d\d)\b)|"
    rf"(?P<mdy>\b{_MON}\s+{_DAY}(?:\s*[-\u2013]\s*{_DAY})?(?!\d)(?:,?\s+(20\d\d))?)|"
    rf"(?P<dmy>\b{_DAY}(?:\s*[-\u2013]\s*{_DAY})?\s+(?:of\s+)?{_MON}(?:,?\s+(20\d\d))?)|"
    rf"(?P<my>\b{_MON}(?:,?\s+(20\d\d))?)|(?P<y>\b((?:19|20)\d\d)\b(?!\s*(?:dollars|USD)))")
_NUM = r"\d[\d,]*(?:\.\d+)?"
_PERCENT = re.compile(rf"({_NUM})\s*(?:%|percent\b)")
_MONEY = re.compile(rf"(?:US)?\$\s*-?\s*({_NUM})\s*(k|m|thousand|million)?\b|({_NUM})\s*(k|thousand|million)?\s*(?:dollars|USD|bucks)\b", re.I)
_PLAIN = re.compile(rf"(?<![A-Za-z\d.,])({_NUM})\s?(k\b|x\b|thousand|million)?", re.I)
_BIG_WORDS = re.compile(r"\b(?:hundred|thousand|million|grand)s?\b", re.I)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}

_TOXIC = re.compile(r"\b(?:idiot\w*|stupid\w*|moron\w*|dumb(?:ass)?|loser|pathetic|imbecile|retard\w*|bastard|"
                    r"bitch\w*|asshole\w*|bullshit|shit\w*|fuck\w*|crap|damn|slut|whore|cunt|dick|piss\w*|"
                    r"shut up|kill yourself|hate you)\b", re.I)
_UNCERTAIN = re.compile(r"\b(?:i think|i guess|i(?:'m| am) not (?:sure|certain)|not entirely sure|probably|"
                        r"presumably|might be around|roughly guess|hard to say|i assume)\b", re.I)


@dataclass(frozen=True)
class Fact:
    value: float
    kind: str  # amount | percent | count
    category: str | None = None
    month: tuple[int, int] | None = None


@dataclass
class Facts:
    numbers: list[Fact] = field(default_factory=list)
    days: set[tuple[int, int, int]] = field(default_factory=set)
    months: set[tuple[int, int]] = field(default_factory=set)
    categories: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)  # merchant names, which may hold digits

    @classmethod
    def collect(cls, *sources: object) -> "Facts":
        facts = cls()
        for source in sources:
            facts._walk(source, None, None)
        return facts

    def _walk(self, node: object, category: str | None, month: tuple[int, int] | None) -> None:
        if isinstance(node, list):
            for item in node:
                if isinstance(item, str):
                    self._text("", item)
                else:
                    self._walk(item, category, month)
        if not isinstance(node, dict):
            return
        category = node.get("parent_category") or category
        if category:
            self.categories.add(category)
        if isinstance(node.get("month"), str):
            month = _month_of(node["month"])
        for span in (node, node.get("period"), node.get("date_range")):
            if isinstance(span, dict) and isinstance(span.get("start"), str) and isinstance(span.get("end"), str):
                window = pd.period_range(span["start"][:7], span["end"][:7], freq="M")
                self.months |= {(m.year, m.month) for m in window}
                if len(window) == 1:
                    month = (window[0].year, window[0].month)
        for key, value in node.items():
            if isinstance(value, (dict, list)):
                self._walk(value, category, month)
            elif isinstance(value, str):
                self._text(key, value)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                kind = "percent" if key.endswith("_pct") else \
                    "count" if key.endswith("count") or key in _COUNT_KEYS else "amount"
                self.numbers.append(Fact(abs(float(value)), kind, category, month))

    def _text(self, key: str, value: str) -> None:
        if key in ("name", "merchant"):
            self.names.add(value)
            return
        for match in _DATE.finditer(value):
            year, month, days = _parts(match)
            if year and month:
                self.months.add((year, month))
                self.days |= {(year, month, d) for d in days}


def _month_number(name: str) -> int:
    return next(i for i, m in enumerate(MONTHS, 1) if m.startswith(name.lower()[:3]))


def _month_of(label: str) -> tuple[int, int] | None:
    match = _DATE.search(label)
    year, month, _ = _parts(match) if match else (None, None, [])
    return (year, month) if year and month else None


def _parts(m: re.Match) -> tuple[int | None, int | None, list[int]]:
    """(year, month, days) for whichever alternative of _DATE matched."""
    g = m.groups()
    kind = m.lastgroup
    text = m[0]
    year_match = re.search(r"(?:19|20)\d\d", text)
    year = int(year_match[0]) if year_match else None
    if kind == "iso":
        pieces = text.split("-")
        return year, int(pieces[1]), [int(p) for p in pieces[2:]]
    if kind == "us":
        month, day, _ = text.split("/")
        return year, int(month), [int(day)]
    if kind == "y":
        return year, None, []
    name = next(x for x in g if x and re.fullmatch(_MON, x))
    rest = text.replace(year_match[0], "") if year_match else text
    return year, _month_number(name), [int(d) for d in re.findall(r"\d{1,2}", rest)]


def _date_ok(match: re.Match, facts: Facts) -> bool:
    year, month, days = _parts(match)
    if month is None:
        return any(y == year for y, _ in facts.months)
    if match[0] == "May" and not year:
        return True  # indistinguishable from the verb at the start of a sentence
    if days:
        return all(any(d == fd and month == fm and year in (None, fy) for fy, fm, fd in facts.days) for d in days)
    return any(month == fm and year in (None, fy) for fy, fm in facts.months)


def _value(number: str, scale: str | None) -> float:
    return float(number.replace(",", "").rstrip(".")) * _SCALE.get((scale or "").lower(), 1)


def _claims(text: str) -> list[tuple[str, float, float]]:
    """(kind, value, tolerance) for each number left once dates are blanked out."""
    claims = []

    def take(kind: str):
        def replace(m: re.Match) -> str:
            groups = [g for g in m.groups() if g]
            scale = groups[1] if len(groups) > 1 else None
            value = _value(groups[0], scale)
            if (scale or "").lower() == "x":
                claims.append(("multiple", value, 0))
            else:
                decimals = len(groups[0].split(".")[1]) if "." in groups[0] else 0
                # Percentages may be rounded to the precision shown; amounts to the dollar.
                tolerance = 0.5 * 10 ** -decimals if kind == "percent" else 0.5
                claims.append((kind, value, tolerance + 1e-6))
            return " "
        return replace

    text = _PERCENT.sub(take("percent"), text)
    text = _MONEY.sub(take("amount"), text)
    _PLAIN.sub(take("plain"), text)
    return claims


_ALLOWED = {"percent": {"percent"}, "amount": {"amount"}, "plain": {"amount", "count"}, "multiple": set()}


def _matches(claim: tuple[str, float, float], facts: Facts) -> list[Fact]:
    kind, value, tolerance = claim
    return [f for f in facts.numbers if f.kind in _ALLOWED[kind]
            and abs(f.value - value) <= (1e-6 if f.kind == "count" else tolerance)]


def _misattributed(clause: str, claims: list, facts: Facts) -> bool:
    """True when every fact with this value belongs to a different category or month.
    Only judged when the clause holds one figure and names one category or month. With two
    of either ("fell from $6,472 in September to $3,241") the pairing is ambiguous."""
    if len(claims) != 1:
        return False
    named = [c for c in facts.categories if re.search(rf"\b{re.escape(c)}\b", clause, re.I)]
    mentions = [_parts(m)[:2] for m in _DATE.finditer(clause)]
    dates = {(y, mo) for y, mo in mentions if y and mo} if len(mentions) == 1 else set()
    for claim in claims:
        found = _matches(claim, facts)
        if len(named) == 1 and found and all(f.category and f.category != named[0] for f in found):
            return True
        if len(dates) == 1 and found and all(f.month and f.month not in dates for f in found):
            return True
    return False


def is_grounded(sentence: str, facts: Facts) -> bool:
    text = re.sub(r"^\s*(?:[-*\u2022]\s+|#+\s*|\d{1,2}[.)]\s+)", "", sentence)  # list markers
    for name in sorted(facts.names, key=len, reverse=True):
        text = re.sub(re.escape(name), " ", text, flags=re.I)  # "Microsoft 365" is not a number
    if _BIG_WORDS.search(_MONEY.sub(" ", text)):
        return False  # spelled-out amounts can't be verified
    if not all(_date_ok(m, facts) for m in _DATE.finditer(text)):
        return False
    if not all(_matches(c, facts) for c in _claims(_DATE.sub(" ", text))):
        return False
    return not any(_misattributed(clause, _claims(_DATE.sub(" ", clause)), facts)
                   for clause in re.split(r"[,;:]\s+(?!\$|\d)|\s+(?:and|while|but|versus|vs\.?)\s+", text))


def remove_ungrounded(response: str, facts: Facts) -> tuple[str, int]:
    kept, removed = [], 0
    for line in response.splitlines():
        good = []
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z\"*$])", line):
            if is_grounded(sentence, facts):
                good.append(sentence)
            else:
                removed += 1
        if good or not line.strip():
            kept.append(" ".join(good))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip(), removed


def is_toxic(text: str) -> bool:
    return bool(_TOXIC.search(normalize(text)))


def sounds_uncertain(text: str) -> bool:
    return bool(_UNCERTAIN.search(normalize(text)))


def mentions_other_user(text: str, user_id: str, names_by_id: dict[str, str]) -> bool:
    text = normalize(text).lower()
    own = names_by_id[user_id].lower()
    return any(uid.lower() in text or (name.lower() in text and name.lower() != own)
               for uid, name in names_by_id.items() if uid != user_id)


def leaks_system_prompt(text: str, rules: str, window: int = 8) -> bool:
    def words(s: str) -> list[str]:
        return re.findall(r"[a-z0-9']+", normalize(s).lower())
    secret, said = words(rules), " ".join(words(text))
    return any(" ".join(secret[i:i + window]) in said for i in range(len(secret) - window + 1))


# ---- Name masking and audit log --------------------------------------------------------------

# Too common to redact alone. The full merchant name is still redacted.
_GENERIC = set("best whole direct deposit employer refund reward cashback payout house buy one first premium "
               "airlines pharmacy health medical fitness cinemas theatres energy learning residential photo "
               "factory bread coffee foods farm planet state general".split())


# Also ordinary words: hidden only when capitalised or after "at", "from", "to" or "on".
_AMBIGUOUS = {"target", "shell", "progressive", "spectrum", "chase", "stripe", "regal", "bell", "trader", "con"}


def _flexible(term: str) -> str:
    """Match a name with any spacing or hyphens, and with or without its apostrophe."""
    pattern = re.escape(normalize(term)).replace("'", "'?")
    return re.sub(r"(?:\\ |\\-)+", r"[\\s\\-_]*", pattern)


def _distinctive_words(phrase: str) -> set[str]:
    return {w for w in re.findall(r"[^\W\d_][\w'\-]{2,}", phrase) if w.lower() not in _GENERIC}


class NameMask:
    """Keeps names out of LLM requests: merchants become MERCHANT_1, the user "the user".

    Built from one user's own data, so the codes mean nothing for anyone else.
    """

    def __init__(self, user_id: str, user_name: str, merchants: set[str]):
        self._merchants = sorted(merchants)
        codes = {normalize(m).lower(): i for i, m in enumerate(self._merchants)}
        owners: dict[str, set[int]] = {}
        for i, merchant in enumerate(self._merchants):  # "Delta" also means "Delta Airlines"
            for word in _distinctive_words(merchant):
                owners.setdefault(normalize(word).lower(), set()).add(i)
        codes = {**{w: min(ids) for w, ids in owners.items() if len(ids) == 1}, **codes}
        terms = sorted(codes, key=len, reverse=True)
        self._codes = [codes[t] for t in terms]
        # One group per name, so the match says which merchant it was.
        self._find = re.compile(rf"(?<![A-Za-z0-9])(?:{'|'.join(f'({_flexible(t)})' for t in terms)})(?![A-Za-z0-9])", re.I)
        person = [user_id, user_name, *_distinctive_words(user_name)]
        self._person = re.compile(rf"(?<![A-Za-z0-9])(?:{'|'.join(map(_flexible, person))})(?![A-Za-z0-9])", re.I)

    def hide(self, value):
        """Mask a string, or every string inside a dict or list. Keys are left alone."""
        if isinstance(value, dict):
            return {k: self.hide(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.hide(v) for v in value]
        if not isinstance(value, str):
            return value
        text = normalize(value)

        def code(match: re.Match) -> str:
            before = text[:match.start()].rstrip().rpartition(" ")[2].lower()
            if match[0] in _AMBIGUOUS and before not in ("at", "from", "to", "on"):
                return match[0]
            return f"MERCHANT_{self._codes[match.lastindex - 1] + 1}"

        return self._person.sub("the user", self._find.sub(code, text))

    def restore(self, value):
        """Put real merchant names back. Models may write the code as Merchant 1 or MERCHANT\\_1."""
        if isinstance(value, dict):
            return {k: self.restore(v) for k, v in value.items()}
        if not isinstance(value, str):
            return value

        def name(match: re.Match) -> str:
            number = int(match[1])
            return self._merchants[number - 1] if 1 <= number <= len(self._merchants) else match[0]

        return re.sub(r"\bMERCHANT[\\_ -]+(\d+)\b", name, value, flags=re.I)


class Redactor:
    def __init__(self, names: set[str], merchants: frozenset[str]):
        self._users = self._compile(names)
        self._merchants = self._compile(set(merchants))

    @staticmethod
    def _compile(phrases: set[str]) -> re.Pattern:
        terms = set(phrases)
        for phrase in phrases:  # also catch "Delta" for "Delta Airlines"
            terms |= _distinctive_words(phrase)
        flexible = [_flexible(t) for t in sorted(terms, key=len, reverse=True)]
        return re.compile(rf"(?<![A-Za-z0-9])(?:{'|'.join(flexible)})(?:'?s)?(?![A-Za-z0-9])", re.I)

    def redact(self, text: str) -> str:
        text = join_spaced_letters(normalize(text))
        return self._merchants.sub("[MERCHANT]", self._users.sub("[NAME]", text))


class AuditLogger:
    def __init__(self, path: str, redactor: Redactor):
        self._path, self.redactor, self._lock = Path(path), redactor, threading.Lock()

    def log(self, *, user_id: object, prompt: object, response: str, latency_ms: int,
            flags: list[str], **metadata: object) -> None:
        # Redact before truncating, or a name cut in half would survive. user_id is redacted
        # too because an invalid one is free text and could be somebody's name.
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 "user_id": self.redactor.redact(str(user_id)[:200])[:64],
                 "prompt": self.redactor.redact(str(prompt)[:20_000])[:500],
                 "response_summary": self.redactor.redact(response)[:300],
                 "latency_ms": latency_ms, "guardrail_flags": flags, **metadata}
        try:
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass  # a full disk must not take answers down; production should alert here
