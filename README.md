# 🎙️ NoCap AI — Real-Time Voice RAG Agent

Talk to your documents: ask questions by voice, get answers grounded in your own files.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LiveKit](https://img.shields.io/badge/LiveKit-Agents%201.8%2B-black.svg?logo=livekit&logoColor=white)](https://livekit.io/)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG%20Orchestration-purple.svg)](https://www.llamaindex.ai/)
[![Ollama](https://img.shields.io/badge/Ollama-Gemma%203-white.svg?logo=ollama&logoColor=black)](https://ollama.com/)
[![Cartesia](https://img.shields.io/badge/Cartesia-Sonic--2%20TTS-cyan.svg)](https://cartesia.ai/)
[![AssemblyAI](https://img.shields.io/badge/AssemblyAI-Streaming%20STT-blueviolet.svg)](https://www.assemblyai.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **NoCap AI** is a ultra-responsive, real-time voice assistant powered by **LiveKit Agents**, **LlamaIndex RAG**, and local LLMs via **Ollama**. It talks with zero delay, delivers verified factual answers from your custom knowledge documents without hallucinating ("no cap"), and brings a witty, dynamic conversational personality.

---

## 📌 Table of Contents

- [✨ Features](#-features)
- [🏗️ System Architecture](#️-system-architecture)
- [📂 Project Structure](#-project-structure)
- [⚙️ Tech Stack & Integrations](#️-tech-stack--integrations)
- [🚀 Quickstart Guide](#-quickstart-guide)
  - [1. Prerequisites](#1-prerequisites)
  - [2. Clone & Setup Virtual Environment](#2-clone--setup-virtual-environment)
  - [3. Install Dependencies](#3-install-dependencies)
  - [4. Configure Environment Variables](#4-configure-environment-variables)
  - [5. Setup Knowledge Base Documents](#5-setup-knowledge-base-documents)
  - [6. Pull Local LLM & Embedding Model](#6-pull-local-llm--embedding-model)
- [🎮 Running the Agent](#-running-the-agent)
  - [Development Mode (LiveKit Cloud)](#development-mode-livekit-cloud)
  - [Console Mode (Local Mic & Speaker)](#console-mode-local-mic--speaker)
- [🧩 How It Works (Deep Dive)](#-how-it-works-deep-dive)
  - [LiveKit 1.8+ Adapter Bridge](#livekit-18-adapter-bridge)
  - [RAG Indexing & Vector Search](#rag-indexing--vector-search)
  - [Voice Lifecycle & Interruption Handling](#voice-lifecycle--interruption-handling)
- [📄 License](#-license)

---

## ✨ Features

- **⚡ Sub-Second Voice-to-Voice Latency:** End-to-end streaming pipeline linking speech-to-text, LLM token generation, and audio synthesis.
- **📚 Grounded Retrieval-Augmented Generation (RAG):** Answers user questions strictly using vectorized PDFs (`docs/`) with LlamaIndex and persistent local storage.
- **🔒 Private Local Inference:** Powered by Ollama (`gemma3`) and Hugging Face local embeddings (`BAAI/bge-small-en-v1.5`), keeping LLM computation private.
- **🗣️ Natural Voice Experience:**
  - **Speech-to-Text (STT):** AssemblyAI real-time streaming recognition.
  - **Voice Activity Detection (VAD):** Pre-warmed Silero VAD for accurate turn-taking.
  - **Text-to-Speech (TTS):** Cartesia Sonic-2 ultra-realistic conversational voice synthesis with full interruption support.
- **🤖 Personality & Wit:** Tailored system prompts designed specifically for snappy 1-2 sentence spoken dialog.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    User([👤 User / Mic]) -->|Audio Stream| VAD[Silero VAD]
    VAD -->|Active Voice| STT[AssemblyAI STT]
    STT -->|Transcript| StreamAdapter[LlamaIndex LLM Adapter]
    
    subgraph RAG Engine [LlamaIndex & Ollama]
        StreamAdapter -->|Query + History| ChatEngine[Context Chat Engine]
        VectorStore[(Vector Store / docs)] -->|Retrieved Chunks| ChatEngine
        ChatEngine -->|Prompt + Context| LLM[Ollama - Gemma 3]
        LLM -->|Token Stream| ChatEngine
    end

    ChatEngine -->|Async Delta Stream| StreamAdapter
    StreamAdapter -->|LiveKit ChatChunk| TTS[Cartesia Sonic-2 TTS]
    TTS -->|Synthesized Audio| Speaker([🔊 LiveKit Room / Speaker])
```

---

## 📂 Project Structure

```text
NoCap-AI/
├── agent.py                 # Core LiveKit entrypoint, streaming adapter & RAG pipeline
├── requirements.txt         # Python dependencies
├── .env.example             # Template for API keys and LiveKit configuration
├── .gitignore               # Excludes secrets, caches, and persistent index files
├── LICENSE                  # MIT License
├── README.md                # Full project documentation
├── docs/                    # Source PDF knowledge documents
│   ├── company.pdf          # Company information and policies
│   ├── products.pdf         # Product catalog and technical specifications
│   └── faq.pdf              # Frequently asked questions
└── chat-engine-storage/     # (Auto-generated) Persisted LlamaIndex vector store
```

---

## ⚙️ Tech Stack & Integrations

| Layer | Technology | Details |
| :--- | :--- | :--- |
| **Orchestration** | [LiveKit Agents](https://docs.livekit.io/agents/) | Real-time WebRTC room management, worker sessions, audio dispatch |
| **RAG & Indexing** | [LlamaIndex](https://www.llamaindex.ai/) | Vector store indexing, context retriever, chat engine |
| **Embeddings** | [HuggingFace](https://huggingface.co/) | `BAAI/bge-small-en-v1.5` dense embeddings |
| **LLM Engine** | [Ollama](https://ollama.com/) | Local high-speed inference with `gemma3` |
| **Voice Detection** | [Silero VAD](https://github.com/snakers4/silero-vad) | Neural voice activity detection prewarmed in memory |
| **STT** | [AssemblyAI](https://www.assemblyai.com/) | Real-time streaming speech recognition |
| **TTS** | [Cartesia](https://cartesia.ai/) | State-of-the-art Sonic-2 real-time voice synthesis |

---

## 🚀 Quickstart Guide

### 1. Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.com/)** installed and running
- A **[LiveKit Cloud](https://cloud.livekit.io/)** account (or self-hosted LiveKit server)
- API Keys for **[AssemblyAI](https://www.assemblyai.com/)** and **[Cartesia](https://cartesia.ai/)**

---

### 2. Clone & Setup Virtual Environment

```bash
git clone https://github.com/Shahidkhan-0708/NoCap-AI.git
cd NoCap-AI

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env`:

```env
# LiveKit Cloud
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your_livekit_api_key
LIVEKIT_API_SECRET=your_livekit_api_secret

# Cartesia (TTS)
CARTESIA_API_KEY=your_cartesia_api_key

# AssemblyAI (STT)
ASSEMBLYAI_API_KEY=your_assemblyai_api_key
```

---

### 5. Setup Knowledge Base Documents

Place your PDF documents in the `docs/` folder. For example:
- `docs/company.pdf`
- `docs/products.pdf`
- `docs/faq.pdf`

> *When `agent.py` boots for the first time, it automatically indexes all PDFs in `docs/` and saves the vector store in `./chat-engine-storage` for instant restarts.*

---

### 6. Pull Local LLM & Embedding Model

Ensure Ollama is running and download the `gemma3` model:

```bash
ollama pull gemma3
```

---

## 🎮 Running the Agent

### Development Mode (LiveKit Cloud)

Connect your local worker to your LiveKit Cloud room:

```bash
python agent.py dev
```

1. Open your [LiveKit Agents Playground](https://agents-playground.livekit.io/).
2. Connect to your LiveKit Cloud project.
3. Start speaking into your mic! The agent will greet you with **"HELLO BOSS"** and answer any questions from your docs.

### Console Mode (Local Mic & Speaker)

To test directly from your terminal without opening a browser:

```bash
python agent.py console
```

---

## 🧩 How It Works (Deep Dive)

### LiveKit 1.8+ Adapter Bridge

LiveKit Agents 1.8+ expects LLMs to implement the `livekit.agents.llm.LLM` and `LLMStream` interfaces. Since LlamaIndex has its own native async streaming engine (`astream_chat`), `agent.py` contains a custom bridging layer:

```python
class LlamaIndexLLMStream(livekit_llm.LLMStream):
    async def _main_task(self) -> None:
        response_stream = await self._chat_engine.astream_chat(
            user_text,
            chat_history=llama_history,
        )
        async for delta in response_stream.async_response_gen():
            if delta:
                self._event_ch.send_nowait(
                    livekit_llm.ChatChunk(
                        id=str(uuid.uuid4()),
                        delta=livekit_llm.ChoiceDelta(role="assistant", content=delta)
                    )
                )
```

This ensures zero-latency streaming between LlamaIndex RAG and the Cartesia TTS voice synthesizer.

### RAG Indexing & Vector Search

- **Chunking & Indexing:** `SimpleDirectoryReader("docs").load_data()` processes knowledge documents into searchable vectors using `bge-small-en-v1.5`.
- **Persistence:** Serialized into `chat-engine-storage/docstore.json`. Re-indexing is skipped on subsequent runs if the directory already exists.
- **Context Injection:** When the user speaks, LlamaIndex performs semantic search over the vectorized nodes and injects matching excerpts directly into the LLM system context.

### Voice Lifecycle & Interruption Handling

1. **Prewarm:** Silero VAD model is loaded into memory during worker initialization (`prewarm_fnc`) to avoid cold-start delays.
2. **Auto-Subscribe:** When a user joins the room, audio stream subscriptions begin immediately.
3. **Barge-In:** If the user starts speaking while the agent is responding, Silero detects speech and interrupts the Cartesia audio stream instantly.

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.
