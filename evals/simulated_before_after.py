"""SIMULATED before/after eval for the local speech engine.

IMPORTANT -- what this is and is not:
This does NOT run Whisper or any ASR. It generates *simulated* raw ASR
transcripts by applying the documented corruption rules below to the
30 reference sentences in evals/hinglish_cases.json, then scores:
  raw simulated transcript  vs  src/speech normalizer + intent parser
on WER, amount/person/intent accuracy, and local processing latency.

The corruption rules imitate error classes real ASR makes on Hinglish
(aspirate loss, long-vowel shortening, v/b swap, fused spoken amounts,
phonetic English loanwords, dropped honorifics, dropped digit). Some
corruptions are deliberately unfixable locally (a dropped digit in
"2000" -> "200" cannot be recovered deterministically), so the
after-numbers are not 100% -- that gap is the honest signal for when
the parser flags LLM fallback.

Real Whisper baseline numbers are still pending a Groq key + recorded
clips (see evals/hinglish_asr_eval.py). Nothing here may be quoted as
real ASR performance.

Usage:
  python evals/simulated_before_after.py [--json-only]
  python evals/simulated_before_after.py --update-benchmarks
"""
import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.speech import normalize, parse  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "hinglish_asr_eval", ROOT / "evals" / "hinglish_asr_eval.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

# ------------------------------------------------------- corruption rules
# Documented, deterministic. Order matters: phrase fusions first.
PHRASE_CORRUPTIONS = [
    ("paanch sau", "panchso"),        # fused spoken amount
    ("pachaas hazaar", "pachas hazar"),
    ("paanch hazaar", "paanch hazar"),
    ("bees hazaar", "bees hazar"),
    ("teen hazaar", "teen hazar"),
    ("ek lakh", "ek lac"),
    ("aath sau", "aath so"),
]
TOKEN_CORRUPTIONS = {
    # aspirate / long-vowel loss (classic Hinglish ASR)
    "udhaar": "udaar", "kharcha": "karcha", "bharna": "barna",
    "bhar": "bar", "paanch": "panch", "teen": "tin", "bees": "bis",
    "chaar": "char",
    # v/b swap and name phonetics
    "vikram": "bikram", "kavita": "kabita", "deepak": "dipak",
    "ramesh": "rames", "priya": "pria", "sharma": "sarma",
    "ananya": "anania", "gupta": "guptta",
    # English loanwords spelled phonetically
    "salary": "salry", "account": "acount", "balance": "balence",
    "library": "libery", "documents": "documants",
    "scholarship": "scholership", "attendance": "attendence",
    "principal": "prinsipal", "application": "aplikation",
    "wifi": "wify", "password": "pasword", "semester": "semister",
    "placement": "plasment", "admission": "admision",
    "hostel": "hostal", "refund": "rifund", "policy": "polisy",
    "freelance": "frilance", "project": "projet", "total": "totel",
    "rupaye": "rupay", "hazaar": "hazar", "kahan": "kaha",
    # unfixable: dropped digit in an amount (local engine must NOT
    # invent it back; confidence/fallback is the correct behaviour)
    "2000": "200",
}
# Honorifics ASR often drops; normalizer cannot restore them (WER cost,
# no entity cost) -- kept in to avoid a flattering simulation.
DROP_TOKENS = {"bhai", "aunty"}


def corrupt(reference):
    """Apply the documented corruption rules to one reference sentence."""
    text = ev.normalize(reference)
    for clean, corrupted in PHRASE_CORRUPTIONS:
        text = re.sub(rf"\b{re.escape(clean)}\b", corrupted, text)
    out = []
    for token in text.split():
        if token in DROP_TOKENS:
            continue
        out.append(TOKEN_CORRUPTIONS.get(token, token))
    return " ".join(out)


def _entity_ok(expected_value, parsed_value):
    if expected_value is None:
        return None
    if isinstance(expected_value, str) and isinstance(parsed_value, str):
        return expected_value.lower() == parsed_value.lower()
    return expected_value == parsed_value


def run(cases):
    # Warm up imports/caches so local latency is steady-state, not
    # first-call overhead (documented here so the number stays honest).
    parse(normalize("udhaar diye").text, already_normalized=True)
    rows = []
    for case in cases:
        raw = corrupt(case["reference"])
        start = time.perf_counter()
        normalized = normalize(raw)
        parsed = parse(normalized.text, already_normalized=True)
        local_ms = (time.perf_counter() - start) * 1000
        raw_parsed = parse(raw, already_normalized=True)
        expected = case["expected"]
        rows.append({
            "id": case["id"],
            "reference": case["reference"],
            "simulated_raw": raw,
            "normalized": normalized.text,
            "corrections": [c.as_dict() for c in normalized.corrections],
            "wer_raw": round(ev.word_error_rate(case["reference"], raw), 4),
            "wer_normalized": round(
                ev.word_error_rate(case["reference"], normalized.text), 4),
            "amount_ok_raw": _entity_ok(expected["amount"],
                                        raw_parsed.amount),
            "amount_ok_normalized": _entity_ok(expected["amount"],
                                               parsed.amount),
            "person_ok_raw": _entity_ok(expected["person"],
                                        raw_parsed.person),
            "person_ok_normalized": _entity_ok(expected["person"],
                                               parsed.person),
            "intent_ok_raw": _entity_ok(expected["intent"],
                                        raw_parsed.intent),
            "intent_ok_normalized": _entity_ok(expected["intent"],
                                               parsed.intent),
            "confidence": parsed.confidence,
            "needs_llm_fallback": parsed.needs_llm_fallback,
            "local_ms": round(local_ms, 3),
        })

    def acc(key):
        scored = [r[key] for r in rows if r[key] is not None]
        return (round(sum(scored) / len(scored), 4) if scored else None,
                len(scored))

    summary = {
        "label": "SIMULATED raw ASR (documented corruption rules), "
                 "not real Whisper output",
        "cases": len(rows),
        "mean_wer_raw": round(sum(r["wer_raw"] for r in rows) / len(rows), 4),
        "mean_wer_normalized": round(
            sum(r["wer_normalized"] for r in rows) / len(rows), 4),
        "amount_accuracy_raw": acc("amount_ok_raw"),
        "amount_accuracy_normalized": acc("amount_ok_normalized"),
        "person_accuracy_raw": acc("person_ok_raw"),
        "person_accuracy_normalized": acc("person_ok_normalized"),
        "intent_accuracy_raw": acc("intent_ok_raw"),
        "intent_accuracy_normalized": acc("intent_ok_normalized"),
        "llm_fallback_flagged": sum(r["needs_llm_fallback"] for r in rows),
        "local_ms_p50": ev.percentile([r["local_ms"] for r in rows], 50),
        "local_ms_p95": ev.percentile([r["local_ms"] for r in rows], 95),
    }
    return rows, summary


def benchmarks_section(summary):
    def pct(pair):
        value, n = pair
        return "—" if value is None else f"{value * 100:.1f}% (n={n})"

    return "\n".join([
        "<!-- simulated-before-after:start -->",
        "### Simulated before/after (local speech engine, NOT real ASR)",
        "",
        "Status: **simulated**. Raw transcripts were generated by the "
        "documented corruption rules in `evals/simulated_before_after.py` "
        "(aspirate loss, vowel shortening, v/b swap, fused amounts, "
        "phonetic loanwords, dropped honorifics/digit) applied to the 30 "
        "reference sentences -- this is not Whisper output and must not "
        "be quoted as ASR performance. It measures only what the local "
        "`src/speech/` normalizer + intent parser fix, and how fast. "
        "Real Whisper baseline remains pending a Groq key + recorded "
        "clips (table above).",
        "",
        "| Metric (30 cases, simulated) | Raw simulated | After local engine |",
        "|---|---|---|",
        f"| Mean WER | {summary['mean_wer_raw']:.3f} | "
        f"{summary['mean_wer_normalized']:.3f} |",
        f"| Amount accuracy | {pct(summary['amount_accuracy_raw'])} | "
        f"{pct(summary['amount_accuracy_normalized'])} |",
        f"| Person accuracy | {pct(summary['person_accuracy_raw'])} | "
        f"{pct(summary['person_accuracy_normalized'])} |",
        f"| Intent accuracy | {pct(summary['intent_accuracy_raw'])} | "
        f"{pct(summary['intent_accuracy_normalized'])} |",
        f"| Local normalize+parse latency | — | "
        f"P50 {summary['local_ms_p50']} ms / P95 "
        f"{summary['local_ms_p95']} ms |",
        f"| Flagged for LLM fallback | — | "
        f"{summary['llm_fallback_flagged']}/{summary['cases']} |",
        "",
        "Reproduce: `python evals/simulated_before_after.py`",
        "<!-- simulated-before-after:end -->",
        "",
    ])


def update_benchmarks(summary):
    path = ROOT / "BENCHMARKS.md"
    text = path.read_text()
    section = benchmarks_section(summary)
    pattern = re.compile(
        r"<!-- simulated-before-after:start -->.*?"
        r"<!-- simulated-before-after:end -->\n", re.S)
    if pattern.search(text):
        text = pattern.sub(section, text)
    else:
        marker = "## Concurrency"
        text = text.replace(marker, section + "\n" + marker, 1) \
            if marker in text else text.rstrip() + "\n\n" + section
    path.write_text(text)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases",
                        default=str(ROOT / "evals" / "hinglish_cases.json"))
    parser.add_argument("--json-only", action="store_true")
    parser.add_argument("--update-benchmarks", action="store_true",
                        help="write the simulated table into BENCHMARKS.md")
    args = parser.parse_args(argv)

    cases = ev.load_cases(args.cases)
    rows, summary = run(cases)
    if not args.json_only:
        print("SIMULATED before/after -- not real Whisper output")
        print(f"{'id':<12} {'WER raw':>8} {'WER norm':>9} "
              f"{'conf':>5}  simulated raw -> normalized")
        for r in rows:
            print(f"{r['id']:<12} {r['wer_raw']:>8.3f} "
                  f"{r['wer_normalized']:>9.3f} {r['confidence']:>5.2f}  "
                  f"{r['simulated_raw']}  ->  {r['normalized']}")
        print()
        print(json.dumps(summary, indent=2))
    else:
        print(json.dumps({"summary": summary, "rows": rows}, indent=2))
    if args.update_benchmarks:
        path = update_benchmarks(summary)
        print(f"updated {path} (simulated section)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
