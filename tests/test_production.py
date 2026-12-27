"""Production-gap tests: JSON logging, retrieval cache, healthcheck."""
import io
import json
import logging
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from logging_config import JsonFormatter, configure_logging
from retrieval import RetrievalCache


class TestJsonLogging(unittest.TestCase):
    def test_formatter_emits_parseable_json(self):
        record = logging.LogRecord(
            "voice-assistant", logging.INFO, __file__, 1,
            "Participant %s joined", ("u1",), None)
        payload = json.loads(JsonFormatter().format(record))
        self.assertEqual(payload["level"], "INFO")
        self.assertEqual(payload["logger"], "voice-assistant")
        self.assertEqual(payload["message"], "Participant u1 joined")
        self.assertIn("ts", payload)

    def test_configure_logging_writes_json_lines(self):
        configure_logging("WARNING")
        stream = io.StringIO()
        logging.getLogger().handlers[0].stream = stream
        logging.getLogger("test").warning("hello")
        payload = json.loads(stream.getvalue().strip())
        self.assertEqual(payload["message"], "hello")


class TestRetrievalCache(unittest.TestCase):
    def test_hit_normalizes_query_and_copies(self):
        cache = RetrievalCache(max_entries=2)
        cache.put("  Paanch   Sau ", ["a"])
        got = cache.get("paanch sau")
        self.assertEqual(got, ["a"])
        got.append("mutated")
        self.assertEqual(cache.get("paanch sau"), ["a"])
        self.assertEqual(cache.hits, 2)

    def test_miss_and_lru_eviction(self):
        cache = RetrievalCache(max_entries=2)
        self.assertIsNone(cache.get("nope"))
        cache.put("a", [1]); cache.put("b", [2]); cache.get("a")
        cache.put("c", [3])  # evicts b (least recently used)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a"), [1])
        self.assertEqual(len(cache), 2)


class TestHealthcheck(unittest.TestCase):
    def run_health(self, *args, env=None):
        import os
        full_env = dict(os.environ)
        full_env.update(env or {})
        return subprocess.run(
            [sys.executable, "scripts/healthcheck.py", *args],
            cwd=ROOT, capture_output=True, text=True, env=full_env)

    def test_liveness(self):
        result = self.run_health("--liveness")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "ok")

    def test_readiness_missing_keys_fails_without_values(self):
        result = self.run_health(env={"GROQ_API_KEY": "", "LIVEKIT_URL": "",
                                      "LIVEKIT_API_KEY": "", "LIVEKIT_API_SECRET": "",
                                      "CARTESIA_API_KEY": "", "ASSEMBLYAI_API_KEY": ""})
        self.assertEqual(result.returncode, 1)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "error")
        self.assertIn("GROQ_API_KEY", payload["config"])


if __name__ == "__main__":
    unittest.main()
