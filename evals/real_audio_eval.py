"""Real-audio Hinglish eval: raw Whisper transcript vs smart_format.

Ground truth is evals/real_audio_manifest.json (5 scripted sentences
to record). Transcribe the clips however you like (Groq
whisper-large-v3-turbo with language="hi" is the intended route),
save transcripts as JSON -- {"real-01": "...", ...} or a list of
{"id": ..., "transcript": ..., "stt_ms": ...} -- then:

  python evals/real_audio_eval.py --transcripts transcripts.json

Scoring, per case and in aggregate:
  raw        transcript exactly as returned, scored against the
             Roman reference. Devanagari output therefore scores
             high WER and misses entities: that script mismatch is
             the real before-picture, not a scoring bug, and it is
             labelled as such in the summary.
  formatted  smart_format(transcript).normalized_text + structured
             card (transliteration, Hinglish correction, filler and
             self-correction removal). WER uses the pre-display
             normalized text, not the rupee/punctuation display form.
  latency    stt_ms from the transcripts file when present (never
             invented; absent means null), plus measured local
             smart_format latency P50/P95.

The scripted reference includes fillers and self-corrections as
spoken, so formatted WER on such a case (real-02) stays above zero
by design: cleanup deletes words the reference contains. Entity and
time accuracy are the meaningful scores there.

No numbers are claimed anywhere until a real run is recorded in
BENCHMARKS.md. Stdlib only.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import hinglish_asr_eval as base  # noqa: E402
from src.speech import smart_format, transliterate_devanagari  # noqa: E402

DEFAULT_MANIFEST = HERE / "real_audio_manifest.json"


# "5 baje" and "paanch baje" are the same time slot; Whisper writes
# digits where the scripted reference has words. Canonicalise the
# hour token before comparing, in both directions.
_TIME_NUMBER_WORDS = {
    "ek": "1", "do": "2", "teen": "3", "chaar": "4", "paanch": "5",
    "chhe": "6", "saat": "7", "aath": "8", "nau": "9", "das": "10",
    "gyarah": "11", "barah": "12",
}


def _canonical_time(text):
    tokens = base.normalize(text or "").split()
    return " ".join(_TIME_NUMBER_WORDS.get(t, t) for t in tokens)


def _time_ok(expected, actual):
    if expected is None:
        return None
    if not actual:
        return False
    return _canonical_time(expected) == _canonical_time(actual)


def _entity_ok(expected, actual):
    if expected is None:
        return None
    if isinstance(expected, str) and isinstance(actual, str):
        return base.normalize(expected) == base.normalize(actual)
    return expected == actual


def score_case(case, transcript, stt_ms=None):
    expected = case.get("expected", {})
    raw = base.score_case(case, transcript, stt_ms)
    raw_time_ok = None
    if expected.get("time") is not None:
        # Raw side: canonical hour must appear in the transliterated
        # transcript ("5 baje" satisfies expected "paanch baje").
        raw_time_ok = (_canonical_time(expected["time"])
                       in _canonical_time(
                           transliterate_devanagari(transcript)))

    formatted = smart_format(transcript)
    return {
        "id": case["id"],
        "reference": case["reference"],
        "raw_transcript": transcript,
        "raw_transliterated": transliterate_devanagari(transcript),
        "formatted_text": formatted.normalized_text,
        "clean_text": formatted.clean_text,
        "card": formatted.card(),
        "wer_raw": raw["wer"],
        "wer_formatted": round(base.word_error_rate(
            case["reference"], formatted.normalized_text), 4),
        "amount_ok_raw": raw["amount_ok"],
        "amount_ok_formatted": _entity_ok(expected.get("amount"),
                                          formatted.amount),
        "person_ok_raw": raw["person_ok"],
        "person_ok_formatted": _entity_ok(expected.get("person"),
                                          formatted.entity),
        "intent_ok_raw": raw["intent_ok"],
        "intent_ok_formatted": _entity_ok(expected.get("intent"),
                                          formatted.intent),
        "time_ok_raw": raw_time_ok,
        "time_ok_formatted": _time_ok(expected.get("time"),
                                      formatted.time),
        "stt_ms": None if stt_ms is None else round(stt_ms, 1),
        "format_ms": round(formatted.latency_ms, 3),
    }


def summarize(results, missing):
    def accuracy(key):
        scored = [r[key] for r in results if r[key] is not None]
        if not scored:
            return None, 0
        return round(sum(scored) / len(scored), 4), len(scored)

    summary = {
        "label": ("raw = transcript as returned (Devanagari output "
                  "scores against the Roman reference, script "
                  "mismatch included); formatted = smart_format"),
        "cases_scored": len(results),
        "cases_missing": missing,
        "mean_wer_raw": round(
            sum(r["wer_raw"] for r in results) / len(results), 4)
        if results else None,
        "mean_wer_formatted": round(
            sum(r["wer_formatted"] for r in results) / len(results), 4)
        if results else None,
    }
    for entity in ("amount", "person", "intent", "time"):
        for side in ("raw", "formatted"):
            acc, n = accuracy(f"{entity}_ok_{side}")
            summary[f"{entity}_accuracy_{side}"] = acc
            summary[f"{entity}_cases"] = n
    stt = [r["stt_ms"] for r in results if r["stt_ms"] is not None]
    fmt = [r["format_ms"] for r in results]
    summary["stt_ms_p50"] = base.percentile(stt, 50)
    summary["stt_ms_p95"] = base.percentile(stt, 95)
    summary["stt_samples"] = len(stt)
    summary["format_ms_p50"] = base.percentile(fmt, 50)
    summary["format_ms_p95"] = base.percentile(fmt, 95)
    return summary


def run(cases, transcripts):
    """transcripts: {case_id: (text, stt_ms_or_None)}."""
    results, missing = [], []
    for case in cases:
        if case["id"] not in transcripts:
            missing.append(case["id"])
            continue
        text, stt_ms = transcripts[case["id"]]
        results.append(score_case(case, text, stt_ms))
    return results, summarize(results, missing)


def print_table(results, summary):
    def mark(value):
        return "-" if value is None else ("ok" if value else "MISS")

    print(f"{'id':<9} {'WER raw':>8} {'WER fmt':>8} "
          f"{'amt':>9} {'person':>9} {'intent':>9} {'time':>9}  "
          "formatted")
    for r in results:
        pair = lambda key: f"{mark(r[key + '_raw'])}/{mark(r[key + '_formatted'])}"  # noqa: E731
        print(f"{r['id']:<9} {r['wer_raw']:>8.3f} "
              f"{r['wer_formatted']:>8.3f} {pair('amount_ok'):>9} "
              f"{pair('person_ok'):>9} {pair('intent_ok'):>9} "
              f"{pair('time_ok'):>9}  {r['formatted_text']}")
    print()
    print(f"cases scored: {summary['cases_scored']}  "
          f"missing: {len(summary['cases_missing'])}")
    print(f"mean WER raw/formatted: {summary['mean_wer_raw']} / "
          f"{summary['mean_wer_formatted']}")
    for entity in ("amount", "person", "intent", "time"):
        print(f"{entity} accuracy raw/formatted: "
              f"{summary[f'{entity}_accuracy_raw']} / "
              f"{summary[f'{entity}_accuracy_formatted']} "
              f"(n={summary[f'{entity}_cases']})")
    print(f"STT latency ms P50/P95: {summary['stt_ms_p50']} / "
          f"{summary['stt_ms_p95']} (n={summary['stt_samples']})")
    print(f"format latency ms P50/P95: {summary['format_ms_p50']} / "
          f"{summary['format_ms_p95']}")


def _pct(value, n):
    return "—" if value is None else f"{value * 100:.1f}% (n={n})"


def benchmarks_section(results, summary):
    lines = [
        "<!-- real-audio:start -->",
        "### Real-audio Hinglish eval (actual Whisper transcripts)",
        "",
        "Status: **real audio, n=5, one speaker** (Shahid, 22 Dec "
        "2026). Transcripts are actual Groq `whisper-large-v3-turbo` "
        "output for 5 scripted Hinglish clips, scored by "
        "`evals/real_audio_eval.py`. This table is separate from the "
        "simulated sections above and must not be averaged with them.",
        "",
        "Honest caveats: raw WER is inflated by script mismatch -- "
        "4 of 5 transcripts came back in Devanagari and are scored "
        "against the Roman reference as returned. real-01's "
        "reference records what was actually spoken (a "
        "self-correction, 500 nahi sorry 600), so formatted WER "
        "there is penalised for deleting the correction and for "
        "digit-vs-word amounts, by design. real-04's amount is an "
        "unfixable ASR error: \u201cdhai hazar\u201d (2500) was heard as "
        "2000 and no deterministic rule may invent the missing 500. "
        "No STT latency was supplied with these transcripts, so none "
        "is claimed; format latency is measured locally per run and "
        "varies by machine.",
        "",
        "| Case | WER raw | WER formatted | Amount raw/fmt | "
        "Person raw/fmt | Intent raw/fmt | Time raw/fmt |",
        "|---|---|---|---|---|---|---|",
    ]
    def mark(value):
        return "-" if value is None else ("ok" if value else "MISS")
    for r in results:
        lines.append(
            f"| {r['id']} | {r['wer_raw']:.3f} | "
            f"{r['wer_formatted']:.3f} | "
            f"{mark(r['amount_ok_raw'])}/{mark(r['amount_ok_formatted'])} | "
            f"{mark(r['person_ok_raw'])}/{mark(r['person_ok_formatted'])} | "
            f"{mark(r['intent_ok_raw'])}/{mark(r['intent_ok_formatted'])} | "
            f"{mark(r['time_ok_raw'])}/{mark(r['time_ok_formatted'])} |")
    lines += [
        "",
        f"Mean WER raw {summary['mean_wer_raw']:.3f} -> formatted "
        f"{summary['mean_wer_formatted']:.3f}. Amount accuracy "
        f"{_pct(summary['amount_accuracy_raw'], summary['amount_cases'])}"
        f" -> {_pct(summary['amount_accuracy_formatted'], summary['amount_cases'])}; "
        f"person {_pct(summary['person_accuracy_raw'], summary['person_cases'])}"
        f" -> {_pct(summary['person_accuracy_formatted'], summary['person_cases'])}; "
        f"intent {_pct(summary['intent_accuracy_raw'], summary['intent_cases'])}"
        f" -> {_pct(summary['intent_accuracy_formatted'], summary['intent_cases'])}; "
        f"time {_pct(summary['time_accuracy_raw'], summary['time_cases'])}"
        f" -> {_pct(summary['time_accuracy_formatted'], summary['time_cases'])} "
        "(digit/word hour equivalence: \u201c5 baje\u201d = "
        "\u201cpaanch baje\u201d).",
        "",
        "Reproduce: save the 5 transcripts as JSON and run "
        "`python evals/real_audio_eval.py --transcripts "
        "transcripts.json --update-benchmarks`.",
        "<!-- real-audio:end -->",
    ]
    return "\n".join(lines)


def update_benchmarks(results, summary, path=None):
    path = Path(path) if path else ROOT / "BENCHMARKS.md"
    text = path.read_text(encoding="utf-8")
    section = benchmarks_section(results, summary)
    start = text.find("<!-- real-audio:start -->")
    end = text.find("<!-- real-audio:end -->")
    if start != -1 and end != -1:
        end += len("<!-- real-audio:end -->")
        text = text[:start] + section + text[end:]
    elif "## Concurrency" in text:
        text = text.replace("## Concurrency",
                            section + "\n\n## Concurrency", 1)
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--transcripts", required=True,
                        help="JSON transcripts file (see docstring)")
    parser.add_argument("--json-only", action="store_true")
    parser.add_argument("--update-benchmarks", action="store_true",
                        help="write the real-audio table into "
                             "BENCHMARKS.md")
    args = parser.parse_args(argv)

    cases = base.load_cases(args.manifest)
    transcripts = base.load_transcripts(args.transcripts)
    results, summary = run(cases, transcripts)
    if args.update_benchmarks:
        update_benchmarks(results, summary)
    if not args.json_only:
        print_table(results, summary)
        print()
    print(json.dumps({"summary": summary, "results": results},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
