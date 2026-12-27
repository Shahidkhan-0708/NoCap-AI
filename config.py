"""Environment configuration with fail-fast validation (no heavy imports)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    provider: str = "groq"  # "groq" (default) or "ollama" (optional fallback)
    groq_api_key: str = ""
    # llama-3.3-70b-versatile is deprecated on free/developer tiers
    # (shutdown 2026-08-16); gpt-oss-20b is the fast-TTFT default.
    groq_model: str = "openai/gpt-oss-20b"
    ollama_model: str = "gemma3"
    ollama_host: str = "http://localhost:11434"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    docs_dir: Path = ROOT / "docs"
    persist_dir: Path = ROOT / "chat-engine-storage"
    top_k: int = 4
    candidate_k: int = 8

    @property
    def model_name(self) -> str:
        return self.groq_model if self.provider == "groq" else self.ollama_model


def load_settings(env=None, *, require_voice_keys=True) -> Settings:
    env = os.environ if env is None else env
    provider = (env.get("LLM_PROVIDER") or "groq").strip().lower()
    if provider not in ("groq", "ollama"):
        raise RuntimeError(
            f"LLM_PROVIDER must be 'groq' or 'ollama', got {provider!r}"
        )

    required = []
    if provider == "groq":
        required.append("GROQ_API_KEY")
    if require_voice_keys:
        required += [
            "LIVEKIT_URL",
            "LIVEKIT_API_KEY",
            "LIVEKIT_API_SECRET",
            "CARTESIA_API_KEY",
            "ASSEMBLYAI_API_KEY",
        ]
    missing = [name for name in required if not env.get(name)]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
            + ". Copy .env.example to .env and fill them in."
        )

    def _path(name, default):
        value = env.get(name)
        if not value:
            return default
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    return Settings(
        provider=provider,
        groq_api_key=env.get("GROQ_API_KEY", ""),
        groq_model=env.get("GROQ_MODEL") or "openai/gpt-oss-20b",
        ollama_model=env.get("OLLAMA_MODEL") or "gemma3",
        ollama_host=env.get("OLLAMA_HOST") or "http://localhost:11434",
        embed_model=env.get("EMBED_MODEL") or "BAAI/bge-small-en-v1.5",
        docs_dir=_path("DOCS_DIR", ROOT / "docs"),
        persist_dir=_path("PERSIST_DIR", ROOT / "chat-engine-storage"),
        top_k=int(env.get("RETRIEVAL_TOP_K") or 4),
        candidate_k=int(env.get("RETRIEVAL_CANDIDATE_K") or 8),
    )
