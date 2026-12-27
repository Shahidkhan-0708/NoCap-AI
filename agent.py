"""NoCap-AI voice RAG agent.

Pipeline: Silero VAD -> AssemblyAI STT -> hybrid retrieval (dense + BM25)
-> Groq LLM (default; Ollama optional fallback) -> Cartesia TTS, on LiveKit.

Barge-in: LiveKit interruption handling (VAD-based, adaptive on Cloud) stops
TTS playback; an explicit user-speaking handler also calls session.interrupt(),
and the LLM stream task is cancelled, which closes the Groq stream. Per-turn
latency is logged as structured JSON (see telemetry.py / BENCHMARKS.md).
No latency numbers are claimed anywhere until measured with that telemetry.
"""
import asyncio
import hashlib
import logging
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from config import Settings, load_settings
from logging_config import configure_logging
from retrieval import BM25Index, RetrievalCache, reciprocal_rank_fusion
from telemetry import TurnTelemetry, log_metric_event

configure_logging()
logger = logging.getLogger("voice-assistant")

SYSTEM_PROMPT = (
    "You are a friendly, concise voice assistant. Respond in 1-2 short, "
    "conversational sentences suitable for voice. Use the provided context "
    "documents to answer factual questions; if the context does not contain "
    "the answer, say so instead of guessing. For greetings or casual "
    "conversation, respond warmly."
)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "text") and isinstance(item.text, str):
                parts.append(item.text)
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content) if content is not None else ""


def _docs_fingerprint(docs_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in docs_dir.rglob("*")
                       if p.is_file() and p.name != "DEPLOYMENT.md"):
        stat = path.stat()
        digest.update(f"{path.relative_to(docs_dir)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def build_index(settings: Settings):
    """Build or load the vector index; rebuild when docs change. Lazy imports
    keep config/telemetry/retrieval importable without the heavy stack."""
    from llama_index.core import (
        Settings as LlamaSettings,
        SimpleDirectoryReader,
        StorageContext,
        VectorStoreIndex,
        load_index_from_storage,
    )
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    LlamaSettings.embed_model = HuggingFaceEmbedding(model_name=settings.embed_model)

    fingerprint = _docs_fingerprint(settings.docs_dir)
    fingerprint_file = settings.persist_dir / "docs-fingerprint.txt"
    stored = (
        fingerprint_file.read_text().strip()
        if fingerprint_file.exists()
        else None
    )
    docstore = settings.persist_dir / "docstore.json"

    if docstore.exists() and stored == fingerprint:
        storage_context = StorageContext.from_defaults(
            persist_dir=str(settings.persist_dir)
        )
        return load_index_from_storage(storage_context)

    if not settings.docs_dir.exists() or not any(settings.docs_dir.iterdir()):
        raise RuntimeError(
            f"No documents found in {settings.docs_dir}. Add files to index first."
        )
    input_files = [str(p) for p in sorted(settings.docs_dir.rglob("*"))
                   if p.is_file() and p.name != "DEPLOYMENT.md"]
    documents = SimpleDirectoryReader(input_files=input_files).load_data()
    index = VectorStoreIndex.from_documents(documents)
    settings.persist_dir.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(settings.persist_dir))
    fingerprint_file.write_text(fingerprint)
    return index


def build_llm(settings: Settings):
    if settings.provider == "groq":
        from llama_index.llms.groq import Groq

        return Groq(model=settings.groq_model, api_key=settings.groq_api_key)
    from llama_index.llms.ollama import Ollama

    return Ollama(
        model=settings.ollama_model,
        base_url=settings.ollama_host,
        request_timeout=120.0,
        context_window=2048,
        additional_kwargs={"num_ctx": 2048},
    )


class HybridRetriever:
    """Dense vector search + BM25 keyword search, fused with RRF."""

    def __init__(self, index, settings: Settings):
        self._dense = index.as_retriever(similarity_top_k=settings.candidate_k)
        self._settings = settings
        nodes = list(index.docstore.docs.values())
        self._node_text = {node.node_id: node.get_content() for node in nodes}
        self._bm25 = BM25Index(
            [(node.node_id, node.get_content()) for node in nodes]
        )
        self._cache = RetrievalCache()

    async def aretrieve(self, query: str) -> list[str]:
        cached = self._cache.get(query)
        if cached is not None:
            return cached
        dense_nodes = await self._dense.aretrieve(query)
        dense_ids = [n.node.node_id for n in dense_nodes]
        for n in dense_nodes:
            self._node_text.setdefault(n.node.node_id, n.node.get_content())
        bm25_ids = [
            doc_id
            for doc_id, _ in self._bm25.search(query, top_k=self._settings.candidate_k)
        ]
        fused = reciprocal_rank_fusion(
            [dense_ids, bm25_ids], top_k=self._settings.top_k
        )
        results = [self._node_text[doc_id] for doc_id, _ in fused
                   if doc_id in self._node_text]
        self._cache.put(query, results)
        return results


def _make_livekit_llm(settings: Settings, retriever: HybridRetriever, llama_llm):
    """Build the LiveKit LLM adapter. Imports LiveKit lazily so the pure
    modules stay testable without the voice stack installed."""
    from llama_index.core.llms import ChatMessage as LlamaChatMessage, MessageRole
    from livekit.agents import llm as livekit_llm
    from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

    def to_role(role: str) -> MessageRole:
        if role == "user":
            return MessageRole.USER
        if role in ("system", "developer"):
            return MessageRole.SYSTEM
        return MessageRole.ASSISTANT

    class RagLLMStream(livekit_llm.LLMStream):
        def __init__(self, llm_instance, *, chat_ctx, tools=None,
                     conn_options=DEFAULT_API_CONNECT_OPTIONS):
            super().__init__(
                llm_instance,
                chat_ctx=chat_ctx,
                tools=tools or [],
                conn_options=conn_options,
            )

        async def _main_task(self) -> None:
            if not self._chat_ctx.messages:
                return
            user_text = _extract_text(self._chat_ctx.messages[-1].content)
            if not user_text.strip():
                return

            telemetry = TurnTelemetry(
                provider=settings.provider, model=settings.model_name
            )
            stream = None
            try:
                telemetry.mark_retrieval_start()
                contexts = await retriever.aretrieve(user_text)
                telemetry.mark_retrieval_end(len(contexts))

                context_block = "\n\n---\n\n".join(contexts) if contexts else "(no matching documents)"
                messages = [
                    LlamaChatMessage(
                        role=MessageRole.SYSTEM,
                        content=f"{SYSTEM_PROMPT}\n\nContext documents:\n{context_block}",
                    )
                ]
                for msg in self._chat_ctx.messages[:-1]:
                    messages.append(
                        LlamaChatMessage(
                            role=to_role(msg.role),
                            content=_extract_text(msg.content),
                        )
                    )
                messages.append(
                    LlamaChatMessage(role=MessageRole.USER, content=user_text)
                )

                stream = await llama_llm.astream_chat(messages)
                async for chunk in stream:
                    delta = getattr(chunk, "delta", None) or ""
                    if not delta:
                        continue
                    telemetry.mark_first_token()
                    telemetry.chunks += 1
                    self._event_ch.send_nowait(
                        livekit_llm.ChatChunk(
                            id=str(uuid.uuid4()),
                            delta=livekit_llm.ChoiceDelta(
                                role="assistant", content=delta
                            ),
                        )
                    )
                telemetry.finish()
            except asyncio.CancelledError:
                # Barge-in: user started speaking. Stop generating immediately
                # and close the provider stream so no further tokens/TTS queue.
                telemetry.finish(interrupted=True)
                raise
            except Exception as exc:
                telemetry.finish(error=type(exc).__name__)
                logger.exception("Error while generating LLM response")
                raise
            finally:
                if stream is not None and hasattr(stream, "aclose"):
                    try:
                        await stream.aclose()
                    except Exception:
                        pass
                telemetry.log()

    class RagLLM(livekit_llm.LLM):
        def chat(self, *, chat_ctx, tools=None,
                 conn_options=DEFAULT_API_CONNECT_OPTIONS, **kwargs):
            return RagLLMStream(
                self, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options
            )

    return RagLLM()


def prewarm(proc) -> None:
    from livekit.plugins import silero

    proc.userdata["vad"] = silero.VAD.load()
    logger.info("Silero VAD model prewarmed")


async def entrypoint(ctx) -> None:
    from livekit.agents import AutoSubscribe
    from livekit.agents.voice import Agent, AgentSession
    from livekit.plugins import assemblyai, cartesia

    settings = load_settings()
    index = build_index(settings)
    retriever = HybridRetriever(index, settings)
    llama_llm = build_llm(settings)

    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
    participant = await ctx.wait_for_participant()
    logger.info("Participant %s joined; starting voice assistant", participant.identity)

    stt = assemblyai.STT()
    tts = cartesia.TTS(model="sonic-3")
    rag_llm = _make_livekit_llm(settings, retriever, llama_llm)

    # Per-plugin metrics (STT/TTS/LLM latency) as structured JSON logs.
    for kind, component in (("stt", stt), ("tts", tts), ("llm", rag_llm)):
        on = getattr(component, "on", None)
        if callable(on):
            on("metrics_collected", lambda ev, kind=kind: log_metric_event(
                kind, getattr(ev, "metrics", ev)))

    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=stt,
        llm=rag_llm,
        tts=tts,
        turn_handling={
            "interruption": {
                "enabled": True,
                "min_duration": 0.3,
                "min_words": 0,
            }
        },
    )

    @session.on("user_state_changed")
    def _on_user_state_changed(ev) -> None:
        # Explicit barge-in: if the user starts speaking while the agent is
        # speaking or thinking, interrupt immediately. LiveKit stops TTS
        # playback and cancels the in-flight LLM stream task.
        new_state = getattr(ev, "new_state", None)
        if new_state == "speaking" and session.agent_state in ("speaking", "thinking"):
            logger.info("Barge-in detected; interrupting agent")
            session.interrupt()

    agent = Agent(instructions=SYSTEM_PROMPT)
    await session.start(agent=agent, room=ctx.room)
    await session.say("Hello, ask me anything about your documents.", allow_interruptions=True)


if __name__ == "__main__":
    # Validate config before starting the worker so missing keys fail fast
    # with a clear message instead of a cryptic provider error mid-call.
    load_settings()

    from livekit.agents import WorkerOptions, cli

    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
