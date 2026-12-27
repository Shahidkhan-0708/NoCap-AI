import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import load_settings
from retrieval import BM25Index, reciprocal_rank_fusion
from telemetry import TurnTelemetry, percentile

VOICE_ENV = {
    "LIVEKIT_URL": "wss://example.livekit.cloud",
    "LIVEKIT_API_KEY": "key",
    "LIVEKIT_API_SECRET": "secret",
    "CARTESIA_API_KEY": "key",
    "ASSEMBLYAI_API_KEY": "key",
}


class ConfigTests(unittest.TestCase):
    def test_groq_is_default_and_requires_key(self):
        with self.assertRaises(RuntimeError) as ctx:
            load_settings(dict(VOICE_ENV))
        self.assertIn("GROQ_API_KEY", str(ctx.exception))

    def test_groq_settings(self):
        settings = load_settings({**VOICE_ENV, "GROQ_API_KEY": "gsk-test"})
        self.assertEqual(settings.provider, "groq")
        self.assertEqual(settings.model_name, "openai/gpt-oss-20b")

    def test_groq_model_env_override(self):
        settings = load_settings({**VOICE_ENV, "GROQ_API_KEY": "gsk-test",
                                  "GROQ_MODEL": "custom/model"})
        self.assertEqual(settings.model_name, "custom/model")

    def test_ollama_fallback_needs_no_groq_key(self):
        settings = load_settings({**VOICE_ENV, "LLM_PROVIDER": "ollama"})
        self.assertEqual(settings.provider, "ollama")

    def test_bad_provider_rejected(self):
        with self.assertRaises(RuntimeError):
            load_settings({**VOICE_ENV, "LLM_PROVIDER": "openai"})


class RetrievalTests(unittest.TestCase):
    def test_bm25_ranks_exact_term_first(self):
        index = BM25Index([
            ("a", "the cafeteria menu changes every week"),
            ("b", "refund policy for hostel fees and refunds"),
            ("c", "library opening hours"),
        ])
        results = index.search("refund policy", top_k=2)
        self.assertEqual(results[0][0], "b")

    def test_rrf_fuses_rankings(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], top_k=2)
        self.assertEqual({doc for doc, _ in fused}, {"a", "b"})


class TelemetryTests(unittest.TestCase):
    def test_turn_dict_is_json_with_measured_fields(self):
        turn = TurnTelemetry(provider="groq", model="m")
        turn.mark_retrieval_start()
        turn.mark_retrieval_end(3)
        turn.mark_first_token()
        turn.chunks = 5
        payload = turn.finish(interrupted=True)
        json.dumps(payload)
        self.assertTrue(payload["interrupted"])
        self.assertIsNotNone(payload["retrieval_ms"])
        self.assertEqual(payload["retrieved_nodes"], 3)

    def test_percentile(self):
        self.assertEqual(percentile([10, 20, 30, 40], 50), 30)
        self.assertIsNone(percentile([], 95))


if __name__ == "__main__":
    unittest.main()
