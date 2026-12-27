# NoCap AI — Voice RAG Agent

Talk to your documents: ask questions by voice, get answers grounded in your own files.

Pipeline: Silero VAD → AssemblyAI STT → hybrid retrieval (dense vectors + BM25, fused with reciprocal-rank fusion) → Groq LLM → Cartesia TTS, orchestrated with LiveKit Agents and LlamaIndex.

> Honest status: this is a working portfolio project, not a measured production system. Latency is **unmeasured** — the agent logs per-turn latency as structured JSON (see [BENCHMARKS.md](BENCHMARKS.md)), and no latency or accuracy numbers are claimed until recorded there. Retrieval grounding reduces made-up answers but does not eliminate them; the prompt instructs the model to say when the context has no answer.

## Features

- **Groq by default** (`LLM_PROVIDER=groq`, model via `GROQ_MODEL`, default `openai/gpt-oss-20b`, chosen for fast time-to-first-token; the previous default `llama-3.3-70b-versatile` is deprecated on free/developer tiers with shutdown 2026-08-16). Ollama remains an optional local fallback (`LLM_PROVIDER=ollama`); it is not the default and not required.
- **Hybrid retrieval**: dense search over `docs/` (LlamaIndex + `BAAI/bge-small-en-v1.5` embeddings) combined with BM25 keyword search, fused via reciprocal-rank fusion. The index rebuilds automatically when documents change (fingerprint check).
- **Barge-in**: LiveKit interruption handling (Silero VAD; adaptive interruption on LiveKit Cloud) stops TTS playback when the user starts speaking, an explicit user-speaking handler calls `session.interrupt()`, and the in-flight LLM stream task is cancelled, closing the Groq stream.
- **Latency telemetry**: one structured JSON log line per turn (`retrieval_ms`, `llm_ttft_ms`, `llm_total_ms`, interrupted flag) plus LiveKit per-plugin STT/TTS metrics. See [BENCHMARKS.md](BENCHMARKS.md).
- **Fail-fast config**: missing API keys produce one clear startup error naming the variables, instead of a provider error mid-call.
- **Voice stack**: AssemblyAI streaming STT, Cartesia Sonic-3 TTS, prewarmed Silero VAD.
- **Own deterministic speech engine** (`src/speech/`, zero API, stdlib only): an energy VAD gate with adaptive noise floor and hangover (Silero used only if already installed, honestly reported), a Hinglish normalizer that fixes predictable ASR errors (`udaar` → `udhaar`, `panchso` → `paanch sau`) via phonetic folding + bounded edit distance against a domain lexicon, and an intent/slot parser (amount/person/intent with confidence) that handles high-confidence commands locally and flags only uncertain turns for LLM fallback. Simulated before/after numbers (documented corruption rules, **not** real Whisper output) are in [BENCHMARKS.md](BENCHMARKS.md); reproduce with `python evals/simulated_before_after.py`.
- **2-pass smart Hinglish dictation** (`src/speech/dictation_pipeline.py` + `smart_formatter.py`): Pass 1 shows normalized partials live (local, <15 ms budget); on a ≥350 ms pause (VadGate segments) Pass 2 rewrites the utterance — filler removal (`umm`, `matlab`, `arre`, `woh kya kehte hain`), mid-sentence self-correction resolution keeping only the final amount/time/person/date (`paanch sau nahi sorry chhe sau` → ₹600), Indian currency formatting (₹1,00,000), punctuation, and a structured `{intent, entity, amount, time, clean_text}` card. Speaking again mid-Pass-2 cancels the rewrite (barge-in) with measured cancel latency. Simulated eval on 15 hand-written dictation cases (**not** real Whisper output): `python evals/dictation_eval.py`, numbers in [BENCHMARKS.md](BENCHMARKS.md). Devanagari Whisper output (language `hi`) is transliterated to Roman Hinglish first — common-word dictionary (`हमारी` → `hamari`, `वेबसाइट` → `website`) plus akshara fallback with Hindi schwa deletion — inside the normalizer, so dictation, parsing and amount extraction all accept either script.

Note on privacy: STT (AssemblyAI), LLM (Groq), and TTS (Cartesia) are cloud APIs — audio and transcripts leave the machine. Only embeddings and the vector index are local.

## Project structure

```text
NoCap-AI/
├── agent.py            # LiveKit entrypoint, RAG turn pipeline, barge-in
├── config.py           # Env config + validation (Groq default)
├── retrieval.py        # BM25 + reciprocal-rank fusion (pure Python)
├── telemetry.py        # Per-turn latency telemetry (structured JSON)
├── tests/test_core.py  # Offline unit tests (config/retrieval/telemetry)
├── scripts/stress_sessions.py  # 10-session connect scaffold (unmeasured)
├── scripts/smoke_groq.py       # One retrieval + Groq stream, prints telemetry JSON
├── evals/hinglish_cases.json   # 30 code-switched Hinglish ASR cases (ledger + RAG)
├── evals/hinglish_asr_eval.py  # WER + amount/person/intent accuracy + STT latency
├── evals/simulated_before_after.py  # SIMULATED corruption before/after for src/speech
├── evals/dictation_cases.json  # 15 SIMULATED dictation cases (fillers/self-corrections)
├── evals/dictation_eval.py     # SIMULATED raw vs 2-pass dictation eval + barge-in cancel
├── src/speech/         # Own zero-API engine: vad_gate + hinglish_normalizer + intent_slot_parser
│                       # + smart_formatter + dictation_pipeline (2-pass dictation)
├── tests/test_speech_engine.py  # Unit tests per speech module + simulated eval
├── tests/test_dictation.py      # Smart formatter/pipeline/barge-in + simulated eval tests
├── BENCHMARKS.md       # Measurement method + results table (unmeasured)
├── requirements.txt
├── .env.example
└── docs/               # Source documents to index (PDFs)
```

## Quickstart

Prerequisites: Python 3.10+, a LiveKit Cloud project, and API keys for Groq, AssemblyAI, and Cartesia.

```bash
git clone https://github.com/Shahidkhan-0708/NoCap-AI.git
cd NoCap-AI
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env        # fill in keys; GROQ_API_KEY required by default
```

Place documents in `docs/`, then run:

```bash
python agent.py dev       # connect worker to LiveKit Cloud; join via Agents Playground
python agent.py console   # local mic/speaker test
```

First boot indexes `docs/` into `chat-engine-storage/`; later boots reuse it unless documents changed.

Optional local fallback instead of Groq: set `LLM_PROVIDER=ollama`, run Ollama, and `ollama pull gemma3` (or set `OLLAMA_MODEL`).

## Tests

Offline unit tests (no API keys needed):

```bash
python -m unittest discover -s tests
```

Live voice behaviour (barge-in timing, latency, retrieval quality) can only be verified with real keys and a live room — see BENCHMARKS.md for the measurement procedure.

Hinglish ASR eval (WER + amount/person/intent accuracy on 30 code-switched cases, clean and 15 dB SNR noisy): see `evals/hinglish_asr_eval.py --help`. Not yet measured; no ASR numbers are claimed.

Real-audio eval: `evals/real_audio_manifest.json` holds 5 scripted ground-truth sentences to record; transcribe the clips, save transcripts JSON, then `python evals/real_audio_eval.py --transcripts transcripts.json` scores raw transcript vs `smart_format` (WER, amount/person/intent/time accuracy, STT + format latency). Not yet run on real clips; no numbers claimed.

## Known limitations

- No token server/frontend yet: joining is via LiveKit Agents Playground or console mode.
- No semantic cache or conversation memory beyond the session chat context.
- Concurrency is untested; `scripts/stress_sessions.py` only scaffolds connect checks.
- Retrieval quality (recall/precision) has not been evaluated against a labelled set.

## License

MIT — see [LICENSE](LICENSE).
