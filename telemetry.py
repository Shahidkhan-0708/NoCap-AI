"""Structured per-turn latency telemetry. Measures; never invents numbers."""
import json
import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger("voice-assistant.telemetry")


def _ms(start, end):
    if start is None or end is None:
        return None
    return round((end - start) * 1000, 1)


@dataclass
class TurnTelemetry:
    provider: str = ""
    model: str = ""
    started_at: float = field(default_factory=time.monotonic)
    retrieval_started_at: float = None
    retrieval_ended_at: float = None
    first_token_at: float = None
    ended_at: float = None
    chunks: int = 0
    retrieved_nodes: int = 0
    interrupted: bool = False
    error: str = None

    def mark_retrieval_start(self):
        self.retrieval_started_at = time.monotonic()

    def mark_retrieval_end(self, node_count):
        self.retrieval_ended_at = time.monotonic()
        self.retrieved_nodes = node_count

    def mark_first_token(self):
        if self.first_token_at is None:
            self.first_token_at = time.monotonic()

    def finish(self, *, interrupted=False, error=None):
        self.ended_at = time.monotonic()
        self.interrupted = interrupted
        self.error = error
        return self.to_dict()

    def to_dict(self):
        return {
            "event": "turn_latency",
            "provider": self.provider,
            "model": self.model,
            "retrieval_ms": _ms(self.retrieval_started_at, self.retrieval_ended_at),
            "llm_ttft_ms": _ms(self.retrieval_ended_at or self.started_at, self.first_token_at),
            "llm_total_ms": _ms(self.started_at, self.ended_at),
            "chunks": self.chunks,
            "retrieved_nodes": self.retrieved_nodes,
            "interrupted": self.interrupted,
            "error": self.error,
        }

    def log(self):
        logger.info(json.dumps(self.to_dict()))


_METRIC_FIELDS = (
    "ttft", "ttfb", "duration", "audio_duration", "characters_count",
    "end_of_utterance_delay", "transcription_delay", "cancelled",
    "prompt_tokens", "completion_tokens",
)


def log_metric_event(kind, metrics):
    """Log a LiveKit plugin metrics object (STT/LLM/TTS/EOU) as JSON."""
    payload = {"event": "plugin_metrics", "kind": kind}
    for name in _METRIC_FIELDS:
        value = getattr(metrics, name, None)
        if value is not None:
            # Latency fields arrive in seconds; report milliseconds.
            if name in ("ttft", "ttfb", "duration", "end_of_utterance_delay", "transcription_delay"):
                payload[f"{name}_ms"] = round(float(value) * 1000, 1)
            else:
                payload[name] = value
    logger.info(json.dumps(payload))
    return payload


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))
    return ordered[rank]
