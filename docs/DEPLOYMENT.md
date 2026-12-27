# Deployment

NoCap-AI is a LiveKit Agents worker (no HTTP server of its own). It joins
rooms on LiveKit Cloud; there is no token server/frontend yet, so users join
via the LiveKit Agents Playground or console mode.

## Environment

Copy `.env.example` to `.env` locally, or inject the same variables through
your platform's secret store. Never bake keys into the image or commit `.env`.

| Variable | Required | Notes |
| --- | --- | --- |
| `LLM_PROVIDER` | no | `groq` (default) or `ollama` |
| `GROQ_API_KEY` | if groq | from console.groq.com/keys |
| `GROQ_MODEL` | no | default `openai/gpt-oss-20b` |
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | yes | LiveKit Cloud project keys |
| `CARTESIA_API_KEY` | yes | TTS |
| `ASSEMBLYAI_API_KEY` | yes | STT |
| `EMBED_MODEL`, `RETRIEVAL_TOP_K`, `RETRIEVAL_CANDIDATE_K` | no | retrieval tuning |
| `DOCS_DIR`, `PERSIST_DIR` | no | default `docs/`, `chat-engine-storage/` |
| `LOG_LEVEL` | no | default `INFO`; logs are JSON lines on stdout |

Missing required variables fail startup immediately, naming the variables
(never their values).

## Run

Local:

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in keys
python scripts/healthcheck.py          # readiness: config + docs + index
python agent.py dev                    # worker against LiveKit Cloud
```

Docker:

```bash
docker build -t nocap-ai .
docker run --env-file .env \
  -v nocap-index:/app/chat-engine-storage \
  nocap-ai
```

The image runs as a non-root user. Its `HEALTHCHECK` is liveness only
(light-module imports), because readiness needs runtime-injected keys.
First boot builds the vector index from `docs/` into the
`chat-engine-storage` volume; later boots reuse it unless documents change
(fingerprint check). Mount the volume or every restart re-indexes and
re-downloads the embedding model.

## Verify after deploy

1. `python scripts/healthcheck.py` exits 0 with `"status": "ok"`.
2. Worker logs (JSON) show startup with no config error.
3. Join a room via Agents Playground; ask one document question; confirm a
   `turn_latency` JSON log line with `retrieval_ms` / `llm_ttft_ms`.
4. Interrupt the agent mid-answer once; confirm it stops (barge-in).

## Rollback

The worker is stateless apart from the index volume, so rollback is:
redeploy the previous image tag (or `git checkout <previous-commit>` and
restart). Keep image tags immutable (`nocap-ai:<git-sha>`, never only
`latest`) so the previous version is always one command away:

```bash
docker run --env-file .env -v nocap-index:/app/chat-engine-storage \
  nocap-ai:<previous-git-sha>
```

If a bad deploy also changed documents, the fingerprint check rebuilds the
index on boot; if the persisted index is corrupt, delete the volume's
contents and restart — it rebuilds from `docs/`.

## Backup

What is worth backing up, in order:

1. `docs/` — the source documents (the index is derived from these).
2. `.env` values — in your platform secret store / password manager, never
   in git. Rotating a key = update the secret store and restart.
3. `chat-engine-storage/` volume — optional; only saves re-index time.

There is no database and no user data stored by this worker. Audio and
transcripts go to AssemblyAI/Groq/Cartesia per their retention policies.

## Known gaps (honest)

- No token server/frontend; no per-user auth beyond LiveKit room access.
- Retrieval cache is exact-query, in-process, cleared on restart.
- Latency/concurrency numbers live in BENCHMARKS.md; unmeasured stays
  unclaimed.
