import os
import logging

from dotenv import load_dotenv

from llama_index.llms.ollama import Ollama
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
    Settings,
)
from llama_index.core.chat_engine.types import ChatMode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

import uuid
from typing import Any
from llama_index.core.llms import ChatMessage as LlamaChatMessage, MessageRole
from llama_index.core.chat_engine.types import BaseChatEngine

from livekit import agents
from livekit.agents import (
    AutoSubscribe,
    JobContext,
    JobProcess,
    WorkerOptions,
    cli,
    llm as livekit_llm,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.agents.voice import Agent, AgentSession
from livekit.plugins import assemblyai, cartesia, silero


# ── LlamaIndex LiveKit 1.8+ Adapter ─────────────────────────────────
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


def _to_llama_role(role: str) -> MessageRole:
    if role == "user":
        return MessageRole.USER
    elif role in ("system", "developer"):
        return MessageRole.SYSTEM
    else:
        return MessageRole.ASSISTANT


class LlamaIndexLLMStream(livekit_llm.LLMStream):
    def __init__(
        self,
        llm_instance: livekit_llm.LLM,
        *,
        chat_engine: BaseChatEngine,
        chat_ctx: livekit_llm.ChatContext,
        tools: list[livekit_llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        super().__init__(
            llm_instance,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
        )
        self._chat_engine = chat_engine

    async def _main_task(self) -> None:
        if not self._chat_ctx.messages:
            return

        llama_history = []
        for msg in self._chat_ctx.messages[:-1]:
            llama_history.append(
                LlamaChatMessage(
                    role=_to_llama_role(msg.role),
                    content=_extract_text(msg.content),
                )
            )

        last_msg = self._chat_ctx.messages[-1]
        user_text = _extract_text(last_msg.content)
        if not user_text.strip():
            return

        try:
            logger.info(f"Generating LLM response for: {user_text!r}")
            response_stream = await self._chat_engine.astream_chat(
                user_text,
                chat_history=llama_history,
            )

            chunk_count = 0
            if hasattr(response_stream, "async_response_gen"):
                async for delta in response_stream.async_response_gen():
                    if delta:
                        chunk_count += 1
                        self._event_ch.send_nowait(
                            livekit_llm.ChatChunk(
                                id=str(uuid.uuid4()),
                                delta=livekit_llm.ChoiceDelta(
                                    role="assistant",
                                    content=delta,
                                ),
                            )
                        )
            elif hasattr(response_stream, "response_gen"):
                for delta in response_stream.response_gen:
                    if delta:
                        chunk_count += 1
                        self._event_ch.send_nowait(
                            livekit_llm.ChatChunk(
                                id=str(uuid.uuid4()),
                                delta=livekit_llm.ChoiceDelta(
                                    role="assistant",
                                    content=delta,
                                ),
                            )
                        )
            else:
                full_resp = getattr(response_stream, "response", str(response_stream))
                if full_resp:
                    chunk_count += 1
                    self._event_ch.send_nowait(
                        livekit_llm.ChatChunk(
                            id=str(uuid.uuid4()),
                            delta=livekit_llm.ChoiceDelta(
                                role="assistant",
                                content=full_resp,
                            ),
                        )
                    )
            logger.info(f"Finished generating LLM response ({chunk_count} chunks)")
        except Exception as e:
            logger.exception(f"Error while generating LLM response: {e}")
            raise


class LlamaIndexLLM(livekit_llm.LLM):
    def __init__(self, chat_engine: BaseChatEngine) -> None:
        super().__init__()
        self._chat_engine = chat_engine

    def chat(
        self,
        *,
        chat_ctx: livekit_llm.ChatContext,
        tools: list[livekit_llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs,
    ) -> livekit_llm.LLMStream:
        return LlamaIndexLLMStream(
            self,
            chat_engine=self._chat_engine,
            chat_ctx=chat_ctx,
            tools=tools,
            conn_options=conn_options,
        )


# ── Load environment variables ───────────────────────────────────────
load_dotenv()

# ── Logging ──────────────────────────────────────────────────────────
logger = logging.getLogger("voice-assistant")
logger.setLevel(logging.INFO)

# ── Persistence directory for the vector index ───────────────────────
PERSIST_DIR = "./chat-engine-storage"

# ── LLM & Embedding setup (local via Ollama) ────────────────────────
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

llm = Ollama(
    model="gemma3",
    request_timeout=120.0,
    context_window=2048,
    additional_kwargs={"num_ctx": 2048},
)

Settings.llm = llm
Settings.embed_model = embed_model

# ── Build or load the vector index ──────────────────────────────────────
if not os.path.exists(os.path.join(PERSIST_DIR, "docstore.json")):
    documents = SimpleDirectoryReader("docs").load_data()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
else:
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)


# ── LiveKit prewarm: load Silero VAD model once ─────────────────────
def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()
    logger.info("Silero VAD model prewarmed and ready!")


# ── LiveKit entrypoint ──────────────────────────────────────────────
async def entrypoint(ctx: JobContext):

    chat_engine = index.as_chat_engine(
        chat_mode=ChatMode.CONTEXT,
        system_prompt=(
            "You are a friendly, witty, and concise voice assistant. "
            "Respond in 1-2 short, conversational sentences suitable for voice. "
            "If the user greets you or makes casual conversation, respond warmly. "
            "Use the provided context documents to answer specific factual questions."
        ),
    )

    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    participant = await ctx.wait_for_participant()

    logger.info(
        f"Participant {participant.identity} joined! "
        "Starting voice assistant."
    )

    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=assemblyai.STT(),
        llm=LlamaIndexLLM(chat_engine=chat_engine),
        tts=cartesia.TTS(
            model="sonic-2",
        ),
    )

    agent = Agent(
        instructions=(
            "You are a funny, witty assistant, "
            "who responds with short, concise answers."
        ),
    )

    await session.start(agent=agent, room=ctx.room)

    await session.say(
        "HELLO BOSS",
        allow_interruptions=True,
    )


# ── Main ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting voice agent...")

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
        )
    )