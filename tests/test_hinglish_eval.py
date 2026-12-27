import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

_spec = importlib.util.spec_from_file_location(
    "hinglish_asr_eval",
    os.path.join(os.path.dirname(__file__), "..", "evals",
                 "hinglish_asr_eval.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


class WerTests(unittest.TestCase):
    def test_identical_is_zero_despite_case_and_punctuation(self):
        self.assertEqual(
            ev.word_error_rate("Ramesh ko paanch sau rupaye diye.",
                               "ramesh ko paanch sau rupaye diye"), 0.0)

    def test_one_substitution(self):
        self.assertAlmostEqual(
            ev.word_error_rate("library kitne baje khulti hai",
                               "library kitne baje band hai"), 1 / 5)

    def test_deletion_and_insertion(self):
        self.assertAlmostEqual(
            ev.word_error_rate("a b c d", "a c d e"), 2 / 4)

    def test_empty_hypothesis(self):
        self.assertEqual(ev.word_error_rate("kuch bolo", ""), 1.0)


class AmountTests(unittest.TestCase):
    def test_digits_with_commas(self):
        self.assertEqual(ev.extract_amounts("bill 1,250 rupaye"), [1250])

    def test_hindi_number_words(self):
        self.assertIn(500, ev.extract_amounts("paanch sau rupaye"))
        self.assertIn(50000, ev.extract_amounts("pachas hazaar rupaye"))
        self.assertIn(100000, ev.extract_amounts("ek lakh rupaye"))
        self.assertIn(1500, ev.extract_amounts("dedh hazaar rupaye"))
        self.assertIn(20000, ev.extract_amounts("bees hazaar rupaye"))

    def test_compound_amount(self):
        self.assertIn(1500, ev.extract_amounts("ek hazaar paanch sau"))

    def test_amount_match_and_miss(self):
        self.assertTrue(ev.amount_matches(500, "ramesh ko 500 diye"))
        self.assertFalse(ev.amount_matches(500, "ramesh ko 50 diye"))
        self.assertIsNone(ev.amount_matches(None, "kuch bhi"))


class EntityTests(unittest.TestCase):
    def test_person_case_insensitive(self):
        self.assertTrue(ev.person_matches("Ramesh", "RAMESH ko diye"))
        self.assertFalse(ev.person_matches("Ramesh", "suresh ko diye"))
        self.assertIsNone(ev.person_matches(None, "suresh ko diye"))

    def test_intent_cues(self):
        self.assertTrue(ev.intent_matches(
            "record_loan_given", "ramesh ko paanch sau udhaar diye"))
        self.assertTrue(ev.intent_matches(
            "ask_timing", "library kitne baje khulti hai"))
        self.assertFalse(ev.intent_matches(
            "ask_timing", "library kahan hai"))


class PercentileTests(unittest.TestCase):
    def test_nearest_rank(self):
        values = list(range(10, 110, 10))  # 10..100
        self.assertEqual(ev.percentile(values, 50), 50)
        self.assertEqual(ev.percentile(values, 95), 100)

    def test_empty(self):
        self.assertIsNone(ev.percentile([], 95))


class ScoringTests(unittest.TestCase):
    def test_fake_transcripts_summary(self):
        cases = ev.load_cases(os.path.join(
            os.path.dirname(__file__), "..", "evals", "hinglish_cases.json"))
        self.assertEqual(len(cases), 30)
        fake = {
            "ledger-01": ("ramesh ko 500 rupaye udhaar diye", 300),
            "ledger-03": ("aaj kirana pe 750 rupaye kharcha hua", 500),
            "rag-02": ("library subah kitne baje khulti hai", 400),
        }
        results = [ev.score_case(c, *fake[c["id"]])
                   for c in cases if c["id"] in fake]
        summary = ev.summarize(results, missing=["x"])
        self.assertEqual(summary["cases_scored"], 3)
        self.assertEqual(summary["amount_accuracy"], 1.0)
        self.assertEqual(summary["stt_ms_p50"], 400)
        self.assertEqual(summary["stt_ms_p95"], 500)
        json.dumps(summary)  # must stay JSON-serializable


class NoiseTests(unittest.TestCase):
    def test_noise_at_target_snr(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "clean.wav")
            dst = os.path.join(tmp, "noisy.wav")
            samples = [int(10000 * math.sin(i / 10)) for i in range(8000)]
            with wave.open(src, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))
            measured = ev.add_noise_wav(src, dst, snr_db=15.0)
            self.assertAlmostEqual(measured, 15.0, delta=1.0)
            with wave.open(dst, "rb") as wav:
                self.assertEqual(wav.getnframes(), len(samples))


if __name__ == "__main__":
    unittest.main()
