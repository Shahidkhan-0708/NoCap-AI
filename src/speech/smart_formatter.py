"""Pass 2 smart Hinglish dictation formatter (zero API, stdlib only).

Pass 1 shows raw partials fast; when the speaker pauses, this pass
rewrites the utterance the way a good human typist would:

1. Self-correction resolution -- "paanch sau nahi sorry chhe sau
   rupaye udhaar diye" keeps only the final amount. The same applies
   to time ("5 baje nahi sorry 6 baje"), person and date slots.
   A bare "nahi" counts as a correction marker only when both sides
   carry the same slot type, so plain negation ("nahi chahiye") is
   never eaten.
2. Disfluency/filler removal -- umm, matlab, arre, yaar,
   "woh kya kehte hain", etc. Only the listed fillers are removed;
   meaningful words that look similar ("acha" = good/okay) stay.
3. Display formatting -- Indian currency grouping (₹1,00,000),
   capitalized names, sentence punctuation (? for questions).
4. A structured card {intent, entity, amount, time, clean_text}
   from the existing intent_slot_parser over the corrected text,
   so the UI can render a ledger/query card next to the text.

Everything is deterministic and local: no network, no model. The
corrected pre-display text is kept on the result (``normalized_text``)
because WER scoring should compare transcripts, not ₹ formatting.
"""
import re
import time
from dataclasses import dataclass, field

from .hinglish_normalizer import (
    FRACTION_WORDS, MULTIPLIERS, NUMBER_WORDS, normalize,
    transliterate_devanagari)
from .intent_slot_parser import PERSON_NAMES, parse

# Filler phrases first (longest wins), then single tokens. "matlab"
# alone is a filler, but "mera matlab" is a correction marker and is
# resolved before filler removal, so it never reaches this list.
FILLER_PHRASES = [
    "woh kya kehte hain", "wo kya kehte hain", "kya kehte hain",
    "kya kehte hai", "you know", "i mean",
]
FILLER_TOKENS = {
    "umm", "um", "uh", "uhh", "ah", "hmm", "matlab", "arre", "arey",
    "yaar", "basically", "actually", "like", "toh", "na",
}

# Explicit self-correction markers, longest first.
CORRECTION_MARKERS = [
    "nahi nahi sorry", "nahi sorry", "sorry nahi", "arre nahi",
    "nahi matlab", "mera matlab", "galti ho gayi", "correction",
]

DATE_WORDS = {"aaj", "kal", "parso", "narso"}
TIME_OF_DAY = {"subah", "dopahar", "shaam", "raat"}
QUESTION_CUES = {"kya", "kitna", "kitne", "kitni", "kahan", "kaise",
                 "kab", "kaun", "kyun"}


@dataclass
class SmartFormatResult:
    clean_text: str            # display text: ₹, punctuation, capitals
    normalized_text: str       # corrected transcript, pre-display
    intent: object = None
    entity: object = None      # person slot, capitalized
    amount: object = None      # int rupees or None
    time: object = None        # "6 baje" / "shaam 6 baje" or None
    confidence: float = 0.0
    needs_llm_fallback: bool = True
    removed_fillers: list = field(default_factory=list)
    self_corrections: list = field(default_factory=list)
    corrections: list = field(default_factory=list)
    latency_ms: float = 0.0

    def card(self):
        """Structured JSON card for the UI, per the dictation spec."""
        return {"intent": self.intent, "entity": self.entity,
                "amount": self.amount, "time": self.time,
                "clean_text": self.clean_text}

    def as_dict(self):
        return {**self.card(),
                "normalized_text": self.normalized_text,
                "confidence": round(self.confidence, 3),
                "needs_llm_fallback": self.needs_llm_fallback,
                "removed_fillers": self.removed_fillers,
                "self_corrections": self.self_corrections,
                "corrections": self.corrections,
                "latency_ms": round(self.latency_ms, 3)}


# ------------------------------------------------------------ slot spans
def _amount_spans(tokens):
    """[(start, end, value)] for digit/spoken amounts, end exclusive."""
    spans = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.isdigit():
            # A digit right before "baje" is a time, not an amount.
            if i + 1 < len(tokens) and tokens[i + 1] == "baje":
                i += 1
                continue
            spans.append((i, i + 1, int(token)))
            i += 1
            continue
        value = FRACTION_WORDS.get(token, NUMBER_WORDS.get(token))
        if value is None:
            i += 1
            continue
        total, j = value, i + 1
        if j < len(tokens) and tokens[j] in MULTIPLIERS:
            total = value * MULTIPLIERS[tokens[j]]
            j += 1
            while j < len(tokens) and tokens[j] in NUMBER_WORDS:
                part = NUMBER_WORDS[tokens[j]]
                if j + 1 < len(tokens) and tokens[j + 1] in MULTIPLIERS:
                    part *= MULTIPLIERS[tokens[j + 1]]
                    j += 1
                total += part
                j += 1
            spans.append((i, j, int(round(total))))
            i = j
        else:
            i += 1  # bare number word: could be a time/count, skip
    return spans


def _time_spans(tokens):
    """[(start, end, label)] for "<n> baje" with optional time-of-day."""
    spans = []
    for i, token in enumerate(tokens):
        if token != "baje" or i == 0:
            continue
        prev = tokens[i - 1]
        if not (prev.isdigit() or prev in NUMBER_WORDS):
            continue
        start = i - 1
        # "5 30 baje" (5:30 after punctuation stripping).
        if prev.isdigit() and start > 0 and tokens[start - 1].isdigit():
            start -= 1
        if start > 0 and tokens[start - 1] in TIME_OF_DAY:
            start -= 1
        end = i + 1
        if end < len(tokens) and tokens[end] in TIME_OF_DAY:
            end += 1
        spans.append((start, end, " ".join(tokens[start:end])))
    return spans


def _slot_spans(tokens):
    """All replaceable slots: {kind: [(start, end, value), ...]}."""
    return {
        "amount": _amount_spans(tokens),
        "time": _time_spans(tokens),
        "person": [(i, i + 1, t.capitalize())
                   for i, t in enumerate(tokens) if t in PERSON_NAMES],
        "date": [(i, i + 1, t)
                 for i, t in enumerate(tokens) if t in DATE_WORDS],
    }


# ------------------------------------------------------- self-correction
def _find_marker(tokens):
    """(start, end) of the first explicit correction marker, or None."""
    text = " " + " ".join(tokens) + " "
    best = None
    for marker in CORRECTION_MARKERS:
        idx = text.find(f" {marker} ")
        if idx == -1:
            continue
        start = len(text[:idx].split())
        end = start + len(marker.split())
        if best is None or start < best[0]:
            best = (start, end)
    return best


def _resolve_one_correction(tokens):
    """Resolve one self-correction; return (tokens, record) or None."""
    marker = _find_marker(tokens)
    if marker is None:
        # Bare "nahi" is a marker only if both sides carry the same
        # slot type ("paanch sau nahi chhe sau"); plain negation
        # ("paise nahi chahiye") has no matching slot and is kept.
        for i, token in enumerate(tokens):
            if token != "nahi":
                continue
            left, right = tokens[:i], tokens[i + 1:]
            left_slots, right_slots = _slot_spans(left), _slot_spans(right)
            if any(left_slots[k] and right_slots[k] for k in left_slots):
                marker = (i, i + 1)
                break
        if marker is None:
            return None

    m_start, m_end = marker
    left, right = tokens[:m_start], tokens[m_end:]
    if not right:
        return None
    left_slots, right_slots = _slot_spans(left), _slot_spans(right)

    # The corrected slot is the first slot type the right side states
    # that the left side also stated; that left value is discarded.
    for kind in ("amount", "time", "person", "date"):
        if not (left_slots[kind] and right_slots[kind]):
            continue
        l_start, l_end, old = left_slots[kind][-1]
        r_start, r_end, new = right_slots[kind][0]
        record = {"slot": kind, "old": old, "new": new,
                  "marker": " ".join(tokens[m_start:m_end])}
        right_tail = right[r_end:]
        left_tail = left[l_end:]
        # Speakers usually restate from the corrected slot onward
        # ("Ramesh ko [paanch sau] nahi sorry chhe sau rupaye diye"):
        # keep left prefix + full right side, drop the stale tail.
        # If the right side is only the slot, keep the left tail
        # instead so verbs after the old slot survive.
        if right_tail:
            return left[:l_start] + right, record
        return left[:l_start] + right[r_start:r_end] + left_tail, record

    # Marker but no matching slot (e.g. whole-clause restart):
    # keep the final version only, per dictation convention.
    record = {"slot": "clause", "old": " ".join(left),
              "new": " ".join(right),
              "marker": " ".join(tokens[m_start:m_end])}
    return right, record


def resolve_self_corrections(text):
    """Apply corrections until none remain. Returns (text, records)."""
    tokens = text.split()
    records = []
    for _ in range(5):  # bounded: real utterances correct 1-2 times
        resolved = _resolve_one_correction(tokens)
        if resolved is None:
            break
        tokens, record = resolved
        records.append(record)
    return " ".join(tokens), records


# ---------------------------------------------------------------- fillers
def remove_fillers(text):
    """Strip listed disfluencies. Returns (text, removed list)."""
    removed = []
    padded = f" {text} "
    for phrase in FILLER_PHRASES:
        while f" {phrase} " in padded:
            padded = padded.replace(f" {phrase} ", " ", 1)
            removed.append(phrase)
    out = []
    for token in padded.split():
        if token in FILLER_TOKENS:
            removed.append(token)
        else:
            out.append(token)
    return " ".join(out), removed


# -------------------------------------------------------------- formatting
def indian_grouping(value):
    """1234567 -> '12,34,567' (Indian lakh/crore grouping)."""
    digits = str(int(value))
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


CURRENCY_WORDS = {"rupaye", "rupees", "rupaya"}


def _currency_spans(tokens):
    """Amount spans with explicit currency context only.

    A bare number is not money: "3 main action items" and "p95
    latency" must never render as ₹3 / ₹95 (real-audio failures,
    22 Dec 2026). Only an amount directly followed by (or preceded
    by) rupaye/rupees counts as currency for display.
    """
    spans = []
    for start, end, value in _amount_spans(tokens):
        followed = end < len(tokens) and tokens[end] in CURRENCY_WORDS
        preceded = start > 0 and tokens[start - 1] in CURRENCY_WORDS
        if followed or preceded:
            spans.append((start, end, value))
    return spans


def _currency_format(tokens):
    """Currency-context amount phrases -> ₹X, absorbing 'rupaye'."""
    spans = _currency_spans(tokens)
    if not spans:
        return tokens
    out, i = [], 0
    span_by_start = {s: (e, v) for s, e, v in spans}
    while i < len(tokens):
        if i in span_by_start:
            end, value = span_by_start[i]
            if out and out[-1] in CURRENCY_WORDS:
                out.pop()  # "rupaye 500" -> "₹500", not "rupaye ₹500"
            out.append(f"₹{indian_grouping(value)}")
            i = end
            if i < len(tokens) and tokens[i] in CURRENCY_WORDS:
                i += 1
        else:
            out.append(tokens[i])
            i += 1
    return out


def _display_text(normalized_text, intent):
    tokens = _currency_format(normalized_text.split())
    tokens = [t.capitalize() if t in PERSON_NAMES else t for t in tokens]
    if not tokens:
        return ""
    text = " ".join(tokens)
    text = text[0].upper() + text[1:]
    is_question = (intent or "").startswith("ask_") or bool(
        QUESTION_CUES & set(normalized_text.split()))
    return text + ("?" if is_question else ".")


# Fillers the normalizer's fuzzy lexicon would mangle into real words
# (arre -> aaye, like -> liye, toh -> to) must go before normalization.
# "matlab" is deliberately excluded: "mera matlab" is a correction
# marker and has to survive until correction resolution.
_PRE_STRIP_TOKENS = {"arre", "arey", "like", "toh"}
_PRE_STRIP_PHRASES = ["i mean"]


def _pre_strip_fillers(raw_text):
    # Devanagari Whisper output -> Roman first, or the strip below
    # would delete the whole transcript.
    text = transliterate_devanagari(raw_text or "")
    # Digit-group commas first ("1,250" stays one token), then punct.
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    removed = []
    padded = f" {text} "
    for phrase in _PRE_STRIP_PHRASES:
        while f" {phrase} " in padded:
            padded = padded.replace(f" {phrase} ", " ", 1)
            removed.append(phrase)
    out = []
    for token in padded.split():
        if token in _PRE_STRIP_TOKENS:
            removed.append(token)
        else:
            out.append(token)
    return " ".join(out), removed


# ------------------------------------------------------------------- main
def smart_format(raw_text):
    """Pass 2 rewrite of one raw transcript -> SmartFormatResult."""
    start = time.perf_counter()
    pre_stripped, pre_removed = _pre_strip_fillers(raw_text)
    normalized = normalize(pre_stripped)
    corrected, self_corrections = resolve_self_corrections(normalized.text)
    cleaned, removed_fillers = remove_fillers(corrected)
    removed_fillers = pre_removed + removed_fillers

    parsed = parse(cleaned, already_normalized=True)
    times = _time_spans(cleaned.split())
    time_label = times[0][2] if times else None
    # Card amount comes from amount spans (which exclude "<n> baje"
    # times and bare number words); the parser's amount would read
    # the hour in "6 baje" as ₹6.
    # Card amount needs money evidence: currency context, or a
    # spoken multiplier phrase ("paanch sau"). A bare digit with no
    # rupaye around it is a count/percentile/hour, not an amount.
    cleaned_tokens = cleaned.split()
    money_spans = _currency_spans(cleaned_tokens) or [
        span for span in _amount_spans(cleaned_tokens)
        if span[1] - span[0] > 1]
    amount = money_spans[0][2] if money_spans else None

    return SmartFormatResult(
        clean_text=_display_text(cleaned, parsed.intent),
        normalized_text=cleaned,
        intent=parsed.intent,
        entity=parsed.person,
        amount=amount,
        time=time_label,
        confidence=parsed.confidence,
        needs_llm_fallback=parsed.needs_llm_fallback,
        removed_fillers=removed_fillers,
        self_corrections=self_corrections,
        corrections=[c.as_dict() for c in normalized.corrections],
        latency_ms=(time.perf_counter() - start) * 1000)
