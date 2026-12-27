"""Smoke test: one RAG retrieval + one streaming Groq completion.

Measures retrieval_ms and llm_ttft_ms and prints one telemetry JSON line.
Reads GROQ_API_KEY from the environment (or .env via python-dotenv when
installed); the key is never printed. No latency numbers are claimed
anywhere until this (or the full agent) has actually been run.

Usage:
    GROQ_API_KEY=... python scripts/smoke_groq.py ["your question"]
    GROQ_MODEL=openai/gpt-oss-20b python scripts/smoke_groq.py

Retrieval here is BM25 over docs/ (the keyword half of the agent's hybrid
retriever) so the smoke run needs no embedding model download. The full
agent additionally runs dense retrieval; treat this as a wiring + TTFT
check, not a benchmark.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_settings  # noqa: E402
from retrieval import BM25Index  # noqa: E402
from telemetry import TurnTelemetry  # noqa: E402

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_QUERY = "What is this company about?"


def load_documents(docs_dir):
    """Return [(doc_id, text)] from docs/ (.txt/.md directly, .pdf via pypdf)."""
    documents = []
    for path in sorted(p for p in docs_dir.rglob("*") if p.is_file()):
        suffix = path.suffix.lower()
        if suffix in (".txt", ".md"):
            documents.append((path.name, path.read_text(errors="ignore")))
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                raise RuntimeError(
                    "pypdf is required to read PDF documents. "
                    "Install dependencies first: pip install -r requirements.txt"
                ) from None
            text = "\n".join(
                page.extract_text() or "" for page in PdfReader(str(path)).pages
            )
            documents.append((path.name, text))
    return [(doc_id, text) for doc_id, text in documents if text.strip()]


def stream_groq(settings, messages, telemetry):
    """Stream one chat completion; mark first token; return answer text."""
    payload = json.dumps({
        "model": settings.groq_model,
        "messages": messages,
        "stream": True,
        "temperature": 0.2,
        "max_tokens": 256,
    }).encode()
    request = urllib.request.Request(
        GROQ_CHAT_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    answer_parts = []
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                # Reasoning models may stream a reasoning field before
                # content; either one is a real first token for TTFT.
                token = delta.get("content") or delta.get("reasoning") or ""
                if not token:
                    continue
                telemetry.mark_first_token()
                telemetry.chunks += 1
                if delta.get("content"):
                    answer_parts.append(delta["content"])
    except urllib.error.HTTPError as exc:
        # Status only: never echo headers or the key.
        raise RuntimeError(f"Groq API returned HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Groq API: {exc.reason}") from None
    return "".join(answer_parts).strip()


def main(argv):
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass  # Environment variables alone are enough.

    if not os.environ.get("GROQ_API_KEY"):
        print(
            "Missing required environment variable: GROQ_API_KEY. "
            "Set it in the environment or copy .env.example to .env.",
            file=sys.stderr,
        )
        return 1

    # Voice keys are not needed for this text-only smoke run.
    settings = load_settings(require_voice_keys=False)
    query = argv[1] if len(argv) > 1 else DEFAULT_QUERY

    telemetry = TurnTelemetry(provider="groq", model=settings.groq_model)
    try:
        telemetry.mark_retrieval_start()
        documents = load_documents(settings.docs_dir)
        if not documents:
            raise RuntimeError(f"No readable documents found in {settings.docs_dir}")
        index = BM25Index(documents)
        text_by_id = dict(documents)
        hits = index.search(query, top_k=settings.top_k)
        contexts = [text_by_id[doc_id][:2000] for doc_id, _ in hits]
        telemetry.mark_retrieval_end(len(contexts))

        context_block = "\n\n---\n\n".join(contexts) or "(no matching documents)"
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer in 1-2 short sentences using only the context "
                    "documents. If the context has no answer, say so.\n\n"
                    f"Context documents:\n{context_block}"
                ),
            },
            {"role": "user", "content": query},
        ]
        answer = stream_groq(settings, messages, telemetry)
        payload = telemetry.finish()
    except RuntimeError as exc:
        payload = telemetry.finish(error=type(exc).__name__)
        print(json.dumps(payload))
        print(f"Smoke run failed: {exc}", file=sys.stderr)
        return 1

    payload["query"] = query
    payload["answer"] = answer
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
