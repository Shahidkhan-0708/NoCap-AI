"""SIMULATED 2-pass smart dictation eval.

IMPORTANT -- what this is and is not:
The 15 raw transcripts in evals/dictation_cases.json are hand-written
simulations of how people dictate (fillers, mid-sentence
self-corrections), NOT Whisper output. This measures only what the
local 2-pass pipeline (Pass 1 partial normalize, Pass 2
smart_formatter on pause) does to such transcripts, and how fast:

- WER raw vs WER after Pass 2, against the clean reference
- self-correction accuracy (final slot value kept, old value gone)
- amount / person / intent accuracy, raw parse vs structured card
- Pass 1 latency (budget <15 ms) and Pass 2 latency P50/P95
- barge-in cancel latency, with an injected simulated Pass 2 delay
  (the real formatter takes a few ms; the delay stands in for a slower
  future rewrite and is labelled simulated wherever reported)

Real Whisper dictation numbers remain pending a Groq key + recorded
clips. Nothing here may be quoted as real ASR performance.

Usage:
  python evals/dictation_eval.py [--json-only]
  python evals/dictation_eval.py --update-benchmarks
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

from src.speech import DictationPipeline, parse, smart_format  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "hinglish_asr_eval", ROOT / "evals" / "hinglish_asr_eval.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

BARGE_IN_TRIALS = 20
BARGE_IN_SIMULATED_DELAY_MS = 80.0


def load_cases(path):
    data = json.loads(Path(path).read_text())
    return data["cases"]


def _ok(expected, value):
    if expected is None:
        return None
    if isinstance(expected, str) and isinstance(value, str):
        return expected.lower() == value.lower()
    return expected == value


def _correction_ok(case, result):
    expected = case["self_correction"]
    if expected is None:
        return None
    records = [r for r in result.self_corrections
               if r["slot"] == expected["slot"]]
    if not records or records[-1]["new"] != expected["new"]:
        return False
    # The discarded old value must not survive in the clean text.
    old = str(expected["old"]).lower()
    return old not in result.normalized_text.split()


def run(cases):
    pipeline = DictationPipeline()
    # Warm up so latencies are steady-state, not first-call overhead.
    smart_format("umm ramesh ko paanch sau rupaye udhaar diye")
    rows = []
    for case in cases:
        raw = case["raw"]
        pass1 = pipeline.submit_partial(raw)
        start = time.perf_counter()
        result = smart_format(raw)
        pass2_ms = (time.perf_counter() - start) * 1000
        raw_parsed = parse(raw)  # baseline: parse raw, no Pass 2
        expected = case["expected"]
        rows.append({
            "id": case["id"],
            "raw": raw,
            "reference": case["reference"],
            "clean_text": result.clean_text,
            "normalized_text": result.normalized_text,
            "card": result.card(),
            "wer_raw": round(ev.word_error_rate(case["reference"], raw), 4),
            "wer_pass2": round(
                ev.word_error_rate(case["reference"],
                                   result.normalized_text), 4),
            "correction_ok": _correction_ok(case, result),
            "amount_ok_raw": _ok(expected["amount"], raw_parsed.amount),
            "amount_ok_pass2": _ok(expected["amount"], result.amount),
            "person_ok_raw": _ok(expected["person"], raw_parsed.person),
            "person_ok_pass2": _ok(expected["person"], result.entity),
            "intent_ok_raw": _ok(expected["intent"], raw_parsed.intent),
            "intent_ok_pass2": _ok(expected["intent"], result.intent),
            "time_ok_pass2": _ok(expected["time"], result.time),
            "pass1_ms": round(pass1.latency_ms, 3),
            "pass1_within_budget": pass1.within_budget,
            "pass2_ms": round(pass2_ms, 3),
        })

    # Barge-in: simulated slow Pass 2 (injected delay), user speaks
    # again mid-rewrite; measure onset -> worker acknowledged.
    cancel_ms = []
    slow = DictationPipeline(pass2_delay_ms=BARGE_IN_SIMULATED_DELAY_MS)
    for _ in range(BARGE_IN_TRIALS):
        slow.on_pause(cases[0]["raw"])
        time.sleep(0.01)
        latency = slow.on_speech_start()
        if latency is not None:
            cancel_ms.append(round(latency, 3))

    def acc(key):
        scored = [r[key] for r in rows if r[key] is not None]
        return (round(sum(scored) / len(scored), 4) if scored else None,
                len(scored))

    summary = {
        "label": "SIMULATED raw dictation transcripts (hand-written "
                 "fillers/self-corrections), not real Whisper output",
        "cases": len(rows),
        "mean_wer_raw": round(sum(r["wer_raw"] for r in rows) / len(rows), 4),
        "mean_wer_pass2": round(
            sum(r["wer_pass2"] for r in rows) / len(rows), 4),
        "self_correction_accuracy": acc("correction_ok"),
        "amount_accuracy_raw": acc("amount_ok_raw"),
        "amount_accuracy_pass2": acc("amount_ok_pass2"),
        "person_accuracy_raw": acc("person_ok_raw"),
        "person_accuracy_pass2": acc("person_ok_pass2"),
        "intent_accuracy_raw": acc("intent_ok_raw"),
        "intent_accuracy_pass2": acc("intent_ok_pass2"),
        "time_accuracy_pass2": acc("time_ok_pass2"),
        "pass1_ms_p50": ev.percentile([r["pass1_ms"] for r in rows], 50),
        "pass1_ms_p95": ev.percentile([r["pass1_ms"] for r in rows], 95),
        "pass1_within_budget": sum(r["pass1_within_budget"] for r in rows),
        "pass2_ms_p50": ev.percentile([r["pass2_ms"] for r in rows], 50),
        "pass2_ms_p95": ev.percentile([r["pass2_ms"] for r in rows], 95),
        "barge_in_cancel_ms_p50": ev.percentile(cancel_ms, 50),
        "barge_in_cancel_ms_p95": ev.percentile(cancel_ms, 95),
        "barge_in_trials": len(cancel_ms),
        "barge_in_simulated_delay_ms": BARGE_IN_SIMULATED_DELAY_MS,
    }
    return rows, summary


def benchmarks_section(summary):
    def pct(pair):
        value, n = pair
        return "—" if value is None else f"{value * 100:.1f}% (n={n})"

    return "\n".join([
        "<!-- simulated-dictation:start -->",
        "### Simulated 2-pass smart dictation (NOT real ASR)",
        "",
        "Status: **simulated**. The 15 raw transcripts in "
        "`evals/dictation_cases.json` are hand-written dictation "
        "simulations (fillers, mid-sentence self-corrections), not "
        "Whisper output. Pass 1 shows normalized partials live; "
        "Pass 2 (`src/speech/smart_formatter.py`) fires on a >=350 ms "
        "pause, removes fillers, resolves self-corrections to the "
        "final value, formats ₹/punctuation and emits a structured "
        "card. Barge-in cancel was measured against an injected "
        f"{summary['barge_in_simulated_delay_ms']:.0f} ms simulated "
        "Pass 2 delay (the real formatter takes a few ms). References were "
        "authored alongside the cases, so low Pass 2 WER shows rule "
        "coverage of these patterns, not generalization to unseen "
        "speech. Real Whisper dictation numbers remain pending a "
        "Groq key + recorded clips.",
        "",
        "| Metric (15 cases, simulated) | Raw | After 2-pass |",
        "|---|---|---|",
        f"| Mean WER vs clean reference | {summary['mean_wer_raw']:.3f} | "
        f"{summary['mean_wer_pass2']:.3f} |",
        f"| Self-correction accuracy | — | "
        f"{pct(summary['self_correction_accuracy'])} |",
        f"| Amount accuracy | {pct(summary['amount_accuracy_raw'])} | "
        f"{pct(summary['amount_accuracy_pass2'])} |",
        f"| Person accuracy | {pct(summary['person_accuracy_raw'])} | "
        f"{pct(summary['person_accuracy_pass2'])} |",
        f"| Intent accuracy | {pct(summary['intent_accuracy_raw'])} | "
        f"{pct(summary['intent_accuracy_pass2'])} |",
        f"| Pass 1 partial latency | — | P50 "
        f"{summary['pass1_ms_p50']} ms / P95 {summary['pass1_ms_p95']} ms "
        f"({summary['pass1_within_budget']}/{summary['cases']} "
        "within 15 ms budget) |",
        f"| Pass 2 rewrite latency | — | P50 "
        f"{summary['pass2_ms_p50']} ms / P95 {summary['pass2_ms_p95']} ms |",
        f"| Barge-in cancel latency (simulated delay) | — | P50 "
        f"{summary['barge_in_cancel_ms_p50']} ms / P95 "
        f"{summary['barge_in_cancel_ms_p95']} ms "
        f"(n={summary['barge_in_trials']}) |",
        "",
        "Reproduce: `python evals/dictation_eval.py`",
        "<!-- simulated-dictation:end -->",
        "",
    ])


def update_benchmarks(summary):
    path = ROOT / "BENCHMARKS.md"
    text = path.read_text()
    section = benchmarks_section(summary)
    pattern = re.compile(
        r"<!-- simulated-dictation:start -->.*?"
        r"<!-- simulated-dictation:end -->\n", re.S)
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
                        default=str(ROOT / "evals" / "dictation_cases.json"))
    parser.add_argument("--json-only", action="store_true")
    parser.add_argument("--update-benchmarks", action="store_true",
                        help="write the simulated table into BENCHMARKS.md")
    args = parser.parse_args(argv)

    rows, summary = run(load_cases(args.cases))
    if not args.json_only:
        print("SIMULATED 2-pass dictation -- not real Whisper output")
        for r in rows:
            print(f"{r['id']:<9} WER {r['wer_raw']:.3f} -> "
                  f"{r['wer_pass2']:.3f}  {r['raw']}\n"
                  f"{'':<9} -> {r['clean_text']}  card={r['card']}")
        print()
        print(json.dumps(summary, indent=2))
    else:
        print(json.dumps({"summary": summary, "rows": rows}, indent=2))
    if args.update_benchmarks:
        path = update_benchmarks(summary)
        print(f"updated {path} (simulated dictation section)",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
