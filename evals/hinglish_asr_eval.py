"""Hinglish (code-switched Hindi-English) ASR evaluation.

Why this exists: generic English WER hides the failures that matter for
Indian voice products -- amounts ("paanch sau" vs "500"), Indian names,
and intent words inside Hinglish sentences. This eval scores all three
against evals/hinglish_cases.json (BolKhata ledger entries + NoCap-AI
document questions), plus per-clip STT latency.

Modes:
  # Live: transcribe clips named <case-id>.wav/.mp3/.m4a in a directory
  # via Groq whisper-large-v3-turbo. GROQ_API_KEY from the environment
  # (fail-fast if missing; the key is never printed).
  GROQ_API_KEY=... python evals/hinglish_asr_eval.py --audio-dir clips/

  # Offline: score existing transcripts, no key or network needed.
  # File is JSON: {"ledger-01": "ramesh ko 500 rupaye udhaar diye", ...}
  # or a list of {"id": ..., "transcript": ..., "stt_ms": ...}.
  python evals/hinglish_asr_eval.py --transcripts transcripts.json

  # Noise robustness fixture: mix white noise into a 16-bit PCM WAV at a
  # target SNR (stdlib wave + random only; for other formats use sox or
  # pydub/ffmpeg first, e.g. `sox in.wav out.wav synth whitenoise vol 0.05`
  # or convert to WAV with ffmpeg, then run this).
  python evals/hinglish_asr_eval.py --make-noisy clean.wav noisy.wav --snr-db 15

No numbers are claimed anywhere until a real run is recorded in
BENCHMARKS.md. Stdlib only, so the scorer runs anywhere Python does.
"""
import argparse
import json
import math
import os
import random
import re
import struct
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = Path(__file__).resolve().parent / "hinglish_cases.json"
GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_MODEL = "whisper-large-v3-turbo"
AUDIO_SUFFIXES = (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm")

# Roman-Hindi + English number words a speaker may use for an amount.
NUMBER_WORDS = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5,
    "panch": 5, "chhe": 6, "chhah": 6, "saat": 7, "aath": 8, "nau": 9,
    "das": 10, "gyarah": 11, "barah": 12, "terah": 13, "chaudah": 14,
    "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18,
    "unnees": 19, "bees": 20, "pachchees": 25, "tees": 30,
    "chaalees": 40, "pachaas": 50, "pachas": 50, "saath": 60,
    "sattar": 70, "assi": 80, "nabbe": 90,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
MULTIPLIERS = {
    "sau": 100, "so": 100, "hundred": 100,
    "hazaar": 1000, "hazar": 1000, "thousand": 1000,
    "lakh": 100000, "lac": 100000,
    "crore": 10000000, "karod": 10000000,
}
# dedh hazaar = 1500, dhai hazaar = 2500 (common spoken forms).
FRACTION_WORDS = {"dedh": 1.5, "dhai": 2.5, "aadha": 0.5, "pauna": 0.75}

# Cue words that show the expected intent survived transcription.
# This is a transcript-survival check, not an intent classifier.
INTENT_CUES = {
    "record_loan_given": ["udhaar diye", "udhar diye", "loan diya", "udhaar diya"],
    "record_loan_received": ["udhaar liye", "udhar liye", "udhaar lene", "loan liya"],
    "record_repayment_received": ["wapas mile", "lauta diye", "wapas mil", "lautaye"],
    "record_repayment_made": ["wapas kar diye", "wapas diye", "lauta diya"],
    "add_expense": ["kharcha", "bhar diya", "lag gaye", "ke liye diye", "pe diye"],
    "add_income": ["aaye", "mile", "salary", "income"],
    "query_balance": ["balance", "kitna bacha"],
    "query_expense_total": ["total kharcha", "kharcha kitna"],
    "ask_policy": ["policy", "kya hoga", "rule"],
    "ask_timing": ["kitne baje", "time", "kab"],
    "ask_price": ["kitne rupaye", "rate", "charge", "fees", "price", "kitna hai"],
    "ask_process": ["kaise", "kaun se documents", "form"],
    "ask_location": ["kahan", "kaha", "where"],
    "ask_deadline": ["last date", "deadline", "aakhri tareekh"],
}


def normalize(text):
    """Lowercase, strip accents/punctuation, collapse whitespace.

    Digit-group commas are removed first so "1,250" stays one token.
    """
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace(",", "").replace("₹", " rupaye ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def word_error_rate(reference, hypothesis):
    """WER = (substitutions + deletions + insertions) / reference words."""
    ref = normalize(reference).split()
    hyp = normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    # Levenshtein over word sequences.
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            current.append(min(
                previous[j] + 1,                       # deletion
                current[j - 1] + 1,                    # insertion
                previous[j - 1] + (ref_word != hyp_word),  # substitution
            ))
        previous = current
    return previous[len(hyp)] / len(ref)


def extract_amounts(text):
    """All rupee amounts in a transcript, digits or spoken words.

    Handles "500", "1,250", "paanch sau", "do hazaar", "ek lakh",
    "pachas hazaar", "dedh hazaar", "five hundred".
    """
    tokens = normalize(text).split()
    amounts = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.isdigit():
            amounts.append(int(token))
            i += 1
            continue
        value = None
        if token in FRACTION_WORDS:
            value = FRACTION_WORDS[token]
        elif token in NUMBER_WORDS:
            value = NUMBER_WORDS[token]
            # "pachaas hazaar" handled by multiplier below; "bees hazaar"
            # likewise. A following small number ("ek sau pachaas") is
            # summed after the multiplier.
        if value is not None:
            total = value
            j = i + 1
            if j < len(tokens) and tokens[j] in MULTIPLIERS:
                total = value * MULTIPLIERS[tokens[j]]
                j += 1
                # Remainder: "ek hazaar paanch sau" -> 1000 + 500.
                while j < len(tokens) and tokens[j] in NUMBER_WORDS:
                    part = NUMBER_WORDS[tokens[j]]
                    if j + 1 < len(tokens) and tokens[j + 1] in MULTIPLIERS:
                        part *= MULTIPLIERS[tokens[j + 1]]
                        j += 1
                    total += part
                    j += 1
            amounts.append(int(round(total)))
            i = j
            continue
        if token in MULTIPLIERS:
            amounts.append(MULTIPLIERS[token])
        i += 1
    return amounts


def amount_matches(expected, transcript):
    if expected is None:
        return None
    return expected in extract_amounts(transcript)


def person_matches(expected, transcript):
    if expected is None:
        return None
    normalized = normalize(transcript)
    name = normalize(expected)
    return name in normalized or name.split()[0] in normalized.split()


def intent_matches(expected, transcript):
    if expected is None:
        return None
    normalized = normalize(transcript)
    cues = INTENT_CUES.get(expected, [expected.replace("_", " ")])
    return any(normalize(cue) in normalized for cue in cues)


def percentile(values, pct):
    """Nearest-rank percentile; None for no samples."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def score_case(case, transcript, stt_ms=None):
    expected = case.get("expected", {})
    return {
        "id": case["id"],
        "domain": case.get("domain"),
        "reference": case["reference"],
        "transcript": transcript,
        "wer": round(word_error_rate(case["reference"], transcript), 4),
        "amount_ok": amount_matches(expected.get("amount"), transcript),
        "person_ok": person_matches(expected.get("person"), transcript),
        "intent_ok": intent_matches(expected.get("intent"), transcript),
        "stt_ms": None if stt_ms is None else round(stt_ms, 1),
    }


def summarize(results, missing):
    def accuracy(key):
        scored = [r[key] for r in results if r[key] is not None]
        if not scored:
            return None, 0
        return round(sum(scored) / len(scored), 4), len(scored)

    amount_acc, amount_n = accuracy("amount_ok")
    person_acc, person_n = accuracy("person_ok")
    intent_acc, intent_n = accuracy("intent_ok")
    latencies = [r["stt_ms"] for r in results if r["stt_ms"] is not None]
    return {
        "cases_scored": len(results),
        "cases_missing": missing,
        "mean_wer": round(sum(r["wer"] for r in results) / len(results), 4)
        if results else None,
        "amount_accuracy": amount_acc, "amount_cases": amount_n,
        "person_accuracy": person_acc, "person_cases": person_n,
        "intent_accuracy": intent_acc, "intent_cases": intent_n,
        "stt_ms_p50": percentile(latencies, 50),
        "stt_ms_p95": percentile(latencies, 95),
        "stt_samples": len(latencies),
    }


def print_table(results, summary):
    def mark(value):
        return "-" if value is None else ("ok" if value else "MISS")

    print(f"{'id':<12} {'WER':>6} {'amount':>7} {'person':>7} "
          f"{'intent':>7} {'stt_ms':>9}  transcript")
    for r in results:
        stt = "-" if r["stt_ms"] is None else f"{r['stt_ms']:.0f}"
        print(f"{r['id']:<12} {r['wer']:>6.3f} {mark(r['amount_ok']):>7} "
              f"{mark(r['person_ok']):>7} {mark(r['intent_ok']):>7} "
              f"{stt:>9}  {r['transcript']}")
    print()
    print(f"cases scored: {summary['cases_scored']}  "
          f"missing: {len(summary['cases_missing'])}")
    print(f"mean WER: {summary['mean_wer']}")
    print(f"amount accuracy: {summary['amount_accuracy']} "
          f"(n={summary['amount_cases']})")
    print(f"person accuracy: {summary['person_accuracy']} "
          f"(n={summary['person_cases']})")
    print(f"intent accuracy: {summary['intent_accuracy']} "
          f"(n={summary['intent_cases']})")
    print(f"STT latency ms P50/P95: {summary['stt_ms_p50']} / "
          f"{summary['stt_ms_p95']} (n={summary['stt_samples']})")


def load_cases(path):
    data = json.loads(Path(path).read_text())
    cases = data["cases"] if isinstance(data, dict) else data
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in cases file")
    return cases


def load_transcripts(path):
    """Return {case_id: (transcript, stt_ms_or_None)}."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        return {k: (str(v), None) for k, v in data.items()}
    return {row["id"]: (str(row["transcript"]), row.get("stt_ms"))
            for row in data}


def transcribe_groq(api_key, audio_path, model=DEFAULT_MODEL, language="hi"):
    """One Groq Whisper transcription; returns (text, stt_ms)."""
    boundary = uuid.uuid4().hex
    fields = {
        "model": model,
        "response_format": "json",
        "temperature": "0",
        # Hinglish hint: names/amounts in Roman Hindi + English.
        "prompt": "Hinglish: Hindi and English mixed, Indian names, "
                  "amounts in rupaye, jaise paanch sau rupaye udhaar diye.",
    }
    if language:
        fields["language"] = language
    body = b""
    for name, value in fields.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f'name="{name}"\r\n\r\n{value}\r\n').encode()
    body += (f"--{boundary}\r\nContent-Disposition: form-data; "
             f'name="file"; filename="{audio_path.name}"\r\n'
             "Content-Type: application/octet-stream\r\n\r\n").encode()
    body += audio_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        GROQ_TRANSCRIBE_URL, data=body, method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        # Status only: never echo headers or the key.
        raise RuntimeError(
            f"Groq transcription returned HTTP {exc.code} "
            f"for {audio_path.name}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Groq API: {exc.reason}") from None
    stt_ms = (time.perf_counter() - start) * 1000
    return payload.get("text", "").strip(), stt_ms


def add_noise_wav(in_path, out_path, snr_db=15.0, seed=42):
    """Mix white noise into a 16-bit PCM WAV at the target SNR (dB).

    Stdlib only (wave + random). Other formats: convert to WAV first
    with ffmpeg/sox, or use sox/pydub for the mixing itself.
    Returns the measured SNR of the written file in dB.
    """
    with wave.open(str(in_path), "rb") as src:
        params = src.getparams()
        frames = src.readframes(params.nframes)
    if params.sampwidth != 2:
        raise ValueError("only 16-bit PCM WAV is supported; convert first")
    samples = list(struct.unpack(f"<{len(frames) // 2}h", frames))
    if not samples:
        raise ValueError("empty audio file")
    signal_power = sum(s * s for s in samples) / len(samples)
    if signal_power == 0:
        raise ValueError("silent audio: SNR is undefined")
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise_std = math.sqrt(noise_power)
    rng = random.Random(seed)
    mixed = []
    actual_noise_power = 0.0
    for sample in samples:
        noise = rng.gauss(0, noise_std)
        actual_noise_power += noise * noise
        mixed.append(max(-32768, min(32767, round(sample + noise))))
    actual_noise_power /= len(samples)
    with wave.open(str(out_path), "wb") as dst:
        dst.setparams(params)
        dst.writeframes(struct.pack(f"<{len(mixed)}h", *mixed))
    return 10 * math.log10(signal_power / actual_noise_power)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--audio-dir",
                        help="directory of <case-id>.wav/.mp3/.m4a clips")
    parser.add_argument("--transcripts",
                        help="JSON transcripts file (offline scoring)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--language", default="hi",
                        help="Whisper language hint ('' to omit)")
    parser.add_argument("--make-noisy", nargs=2, metavar=("IN", "OUT"),
                        help="write a noisy copy of a 16-bit PCM WAV")
    parser.add_argument("--snr-db", type=float, default=15.0)
    parser.add_argument("--json-only", action="store_true")
    args = parser.parse_args(argv)

    if args.make_noisy:
        measured = add_noise_wav(args.make_noisy[0], args.make_noisy[1],
                                 snr_db=args.snr_db)
        print(f"wrote {args.make_noisy[1]} "
              f"(target SNR {args.snr_db} dB, measured {measured:.1f} dB)")
        return 0

    if bool(args.audio_dir) == bool(args.transcripts):
        parser.error("give exactly one of --audio-dir or --transcripts")

    cases = load_cases(args.cases)
    results, missing = [], []

    if args.transcripts:
        transcripts = load_transcripts(args.transcripts)
        for case in cases:
            if case["id"] not in transcripts:
                missing.append(case["id"])
                continue
            text, stt_ms = transcripts[case["id"]]
            results.append(score_case(case, text, stt_ms))
    else:
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
        except ImportError:
            pass  # Environment variables alone are enough.
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            print("Missing required environment variable: GROQ_API_KEY. "
                  "Set it in the environment or copy .env.example to .env.",
                  file=sys.stderr)
            return 1
        audio_dir = Path(args.audio_dir)
        for case in cases:
            clip = next((audio_dir / f"{case['id']}{suffix}"
                         for suffix in AUDIO_SUFFIXES
                         if (audio_dir / f"{case['id']}{suffix}").exists()),
                        None)
            if clip is None:
                missing.append(case["id"])
                continue
            text, stt_ms = transcribe_groq(
                api_key, clip, model=args.model,
                language=args.language or None)
            results.append(score_case(case, text, stt_ms))

    summary = summarize(results, missing)
    if not args.json_only:
        print_table(results, summary)
        print()
    print(json.dumps({"summary": summary, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
