"""Deterministic intent + slot parser for Hinglish voice commands.

The engineering decision: most voice commands in this product are
high-frequency, narrow-domain sentences ("Ramesh ko paanch sau udhaar
diye", "library kitne baje khulti hai"). Sending every one to an LLM
costs latency and money and fails offline. So parse locally first with
ordered cue rules over the normalized transcript, extract amount /
person / intent slots, and attach an honest confidence score:

- confidence >= threshold (default 0.7): local fast path, act on it.
- confidence <  threshold: ``needs_llm_fallback=True`` -- the caller
  routes only these uncertain turns to an LLM. The flag is the
  contract; this module never calls a network itself.

Confidence is built from observable evidence, not vibes: how specific
the matched cue is, whether the slots that intent needs are present,
and whether an amount/person was found when the sentence shape implies
one. Every parse carries ``reasons`` so a wrong route is debuggable
from logs.
"""
import time
from dataclasses import dataclass, field

from .hinglish_normalizer import LEXICON, extract_amounts, normalize

# Person vocabulary = name subset of the normalizer lexicon, kept in
# sync by construction: names are the lexicon entries listed here.
PERSON_NAMES = {
    "ramesh", "priya", "amit", "sunita", "vikram", "kavita", "rahul",
    "deepak", "sharma", "ananya", "gupta", "arjun", "pooja", "sneha",
    "rohit", "kiran", "manoj", "seema", "ajay", "vijay", "sanjay",
    "rajesh", "suresh", "mahesh", "nisha", "divya", "karan", "nikhil",
    "isha", "varun", "meera", "kabir", "zoya", "farhan", "imran",
    "aisha", "yusuf", "lakshmi", "venkat", "anil", "sunil", "rekha",
    "geeta", "mohan", "sohan", "ravi", "ashok", "vinod", "pradeep",
}
assert PERSON_NAMES <= LEXICON

# Ordered (intent, cue phrases, cue specificity 0..1). First match wins,
# so specific ledger phrases come before generic question cues, and
# repayment before plain "mile/diye" income/expense shapes.
INTENT_RULES = [
    ("query_balance", ["kitna balance", "balance bacha", "balance kitna"], 0.95),
    ("query_expense_total", ["total kharcha", "kharcha kitna"], 0.95),
    ("record_repayment_made", ["wapas kar diye", "wapas kar diya",
                               "lauta diya", "wapas diye"], 0.95),
    ("record_repayment_received", ["wapas mile", "wapas mil gaye",
                                   "lauta diye", "lautaye"], 0.95),
    ("record_loan_given", ["udhaar diye", "udhaar diya", "loan diya",
                           "udhaar de diye", "udhaar likh"], 0.95),
    ("record_loan_received", ["udhaar liye", "udhaar liya",
                              "udhaar lene", "loan liya"], 0.95),
    ("ask_deadline", ["last date", "deadline"], 0.9),
    ("ask_timing", ["kitne baje", "milne ka time", "kab khulti",
                    "kab khulta"], 0.9),
    ("ask_location", ["kahan hai", "kahan milega", "kahan"], 0.85),
    ("ask_policy", ["refund policy", "policy kya", "kya hoga"], 0.85),
    ("ask_process", ["kaun se documents", "kaise bharna", "kaise bhejun",
                     "kaise"], 0.8),
    ("ask_price", ["kitne rupaye lagenge", "monthly charge", "ka rate",
                   "fees", "kitne rupaye", "charge"], 0.8),
    ("add_income", ["salary", "account me aaye", "rupaye mile",
                    "jama hue", "jama hua", "income", " mile"], 0.85),
    ("add_expense", ["kharcha hua", "kharcha", "bill", "bhar diya",
                     "lag gaye", "ke liye diye"], 0.85),
]

# Slots each intent needs to be actionable locally.
REQUIRED_SLOTS = {
    "record_loan_given": ("amount", "person"),
    "record_loan_received": ("amount", "person"),
    "record_repayment_received": ("amount", "person"),
    "record_repayment_made": ("amount", "person"),
    "add_expense": ("amount",),
    "add_income": ("amount",),
    "query_balance": (),
    "query_expense_total": (),
    "ask_price": (),
    "ask_timing": (),
    "ask_location": (),
    "ask_policy": (),
    "ask_process": (),
    "ask_deadline": (),
}

DEFAULT_THRESHOLD = 0.7


@dataclass
class ParseResult:
    intent: object          # str or None when no rule matched
    amount: object          # int rupees or None
    person: object          # canonical name (capitalized) or None
    confidence: float
    needs_llm_fallback: bool
    normalized_text: str
    corrections: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    latency_ms: float = 0.0

    def as_dict(self):
        return {
            "intent": self.intent,
            "amount": self.amount,
            "person": self.person,
            "confidence": round(self.confidence, 3),
            "needs_llm_fallback": self.needs_llm_fallback,
            "normalized_text": self.normalized_text,
            "corrections": self.corrections,
            "reasons": self.reasons,
            "latency_ms": round(self.latency_ms, 3),
        }


def _extract_person(normalized_text):
    tokens = normalized_text.split()
    for token in tokens:
        if token in PERSON_NAMES:
            return token.capitalize()
    return None


def parse(text, threshold=DEFAULT_THRESHOLD, already_normalized=False):
    """Parse one transcript (raw ASR output is fine; it normalizes first)."""
    start = time.perf_counter()
    if already_normalized:
        normalized_text = text
        corrections = []
    else:
        result = normalize(text)
        normalized_text = result.text
        corrections = [c.as_dict() for c in result.corrections]

    reasons = []
    intent, specificity = None, 0.0
    for name, cues, spec in INTENT_RULES:
        matched = next((c for c in cues if c in normalized_text), None)
        if matched:
            intent, specificity = name, spec
            reasons.append(f"cue {matched!r} -> {name}")
            break
    if intent is None:
        reasons.append("no intent cue matched")

    amounts = extract_amounts(normalized_text)
    amount = amounts[0] if amounts else None
    if len(amounts) > 1:
        reasons.append(f"multiple amounts {amounts}; using first")
    person = _extract_person(normalized_text)
    if person:
        reasons.append(f"person slot: {person}")
    if amount is not None:
        reasons.append(f"amount slot: {amount}")

    # Confidence from evidence: cue specificity is the base; missing
    # required slots and ambiguity pull it down.
    if intent is None:
        confidence = 0.2 if (amount is not None or person) else 0.0
    else:
        confidence = specificity
        for slot in REQUIRED_SLOTS.get(intent, ()):
            value = amount if slot == "amount" else person
            if value is None:
                confidence -= 0.25
                reasons.append(f"missing required slot: {slot}")
        if len(amounts) > 1:
            confidence -= 0.15
    confidence = max(0.0, min(1.0, confidence))

    needs_fallback = confidence < threshold
    if needs_fallback:
        reasons.append(
            f"confidence {confidence:.2f} < {threshold}: LLM fallback")
    else:
        reasons.append(f"confidence {confidence:.2f}: local fast path")

    return ParseResult(
        intent=intent, amount=amount, person=person,
        confidence=round(confidence, 3),
        needs_llm_fallback=needs_fallback,
        normalized_text=normalized_text, corrections=corrections,
        reasons=reasons,
        latency_ms=(time.perf_counter() - start) * 1000)
