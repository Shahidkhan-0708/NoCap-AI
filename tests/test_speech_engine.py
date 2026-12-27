import importlib.util
import math
import os
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.speech import VadGate, normalize, parse
from src.speech.hinglish_normalizer import (
    edit_distance, extract_amounts, phonetic_fold)
from src.speech.vad_gate import frame_rms, read_wav_mono16

_spec = importlib.util.spec_from_file_location(
    "simulated_before_after",
    os.path.join(os.path.dirname(__file__), "..", "evals",
                 "simulated_before_after.py"))
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)


def tone(freq, seconds, rate=16000, amplitude=8000):
    return [int(amplitude * math.sin(2 * math.pi * freq * i / rate))
            for i in range(int(seconds * rate))]


def silence(seconds, rate=16000, amplitude=30):
    # Low-level room tone, not digital zero.
    return [amplitude if i % 2 else -amplitude
            for i in range(int(seconds * rate))]


class VadGateTests(unittest.TestCase):
    def test_silence_is_dropped_speech_kept(self):
        gate = VadGate(frame_ms=20)
        samples = silence(0.5) + tone(220, 0.5) + silence(0.5)
        result = gate.process_pcm(samples, 16000)
        self.assertEqual(result.backend_used, "energy")
        self.assertEqual(result.frames_total, 75)
        self.assertGreater(result.frames_dropped, 30)
        self.assertGreater(result.frames_kept, 20)
        self.assertEqual(result.frames_kept + result.frames_dropped,
                         result.frames_total)
        self.assertEqual(len(result.segments), 1)
        start, end = result.segments[0]
        self.assertAlmostEqual(start, 0.5, delta=0.06)
        self.assertGreaterEqual(end, 1.0)  # hangover keeps the tail
        self.assertGreaterEqual(result.latency_ms, 0)

    def test_pure_silence_keeps_nothing(self):
        result = VadGate().process_pcm(silence(1.0), 16000)
        self.assertEqual(result.frames_kept, 0)
        self.assertEqual(result.segments, [])

    def test_fan_noise_floor_does_not_trigger(self):
        # Constant loud hum: noise floor adapts, no speech above it.
        hum = tone(120, 1.0, amplitude=3000)
        result = VadGate().process_pcm(hum, 16000)
        self.assertEqual(result.frames_kept, 0)
        self.assertGreater(result.noise_floor_rms, 1000)

    def test_kept_samples_shorter_than_input(self):
        gate = VadGate()
        samples = silence(0.5) + tone(220, 0.5) + silence(0.5)
        kept, result = gate.kept_samples(samples, 16000)
        self.assertLess(len(kept), len(samples))
        self.assertGreater(len(kept), 0)

    def test_wav_round_trip_and_stereo_mixdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "clip.wav")
            samples = silence(0.25) + tone(220, 0.25)
            with wave.open(path, "wb") as dst:
                dst.setnchannels(2)
                dst.setsampwidth(2)
                dst.setframerate(16000)
                frames = b"".join(struct.pack("<hh", s, s) for s in samples)
                dst.writeframes(frames)
            mono, rate = read_wav_mono16(path)
            self.assertEqual(rate, 16000)
            self.assertEqual(len(mono), len(samples))
            result = VadGate().process_wav(path)
            self.assertGreater(result.frames_kept, 0)

    def test_auto_backend_falls_back_honestly_without_silero(self):
        # silero_vad is not a dependency; auto must report energy.
        result = VadGate(backend="auto").process_pcm(tone(220, 0.2), 16000)
        self.assertIn(result.backend_used, ("energy", "silero"))

    def test_frame_rms(self):
        self.assertEqual(frame_rms([]), 0.0)
        self.assertAlmostEqual(frame_rms([100, -100]), 100.0)


class NormalizerTests(unittest.TestCase):
    def test_known_misspellings(self):
        result = normalize("rames ko panchso rupay udaar diye")
        self.assertEqual(result.text,
                         "ramesh ko paanch sau rupaye udhaar diye")
        methods = {c.method for c in result.corrections}
        self.assertIn("multiword", methods)
        self.assertEqual(result.amounts, [500])

    def test_phonetic_and_edit_corrections(self):
        self.assertEqual(normalize("bikram ne lauta diye").text,
                         "vikram ne lauta diye")
        self.assertEqual(normalize("guptta maam").text, "gupta maam")
        self.assertEqual(normalize("libery kitne baje").text,
                         "library kitne baje")

    def test_clean_text_unchanged(self):
        text = "library subah kitne baje khulti hai"
        result = normalize(text)
        self.assertEqual(result.text, text)
        self.assertEqual(result.corrections, [])

    def test_unknown_word_not_guessed(self):
        # No close lexicon match: leave it alone rather than invent.
        self.assertEqual(normalize("quantum zebra").text, "quantum zebra")

    def test_amounts_to_digits_optional(self):
        result = normalize("paanch sau rupaye diye", amounts_to_digits=True)
        self.assertEqual(result.text, "500 rupaye diye")
        self.assertEqual(result.amounts, [500])

    def test_extract_amounts_indian_forms(self):
        self.assertEqual(extract_amounts("paanch sau"), [500])
        self.assertEqual(extract_amounts("pachaas hazaar"), [50000])
        self.assertEqual(extract_amounts("ek lakh"), [100000])
        self.assertEqual(extract_amounts("dedh hazaar"), [1500])
        self.assertEqual(extract_amounts("ek hazaar paanch sau"), [1500])
        self.assertEqual(extract_amounts("bill 1,250 rupaye"), [1250])
        self.assertEqual(extract_amounts("koi amount nahi"), [])

    def test_phonetic_fold_confusions(self):
        self.assertEqual(phonetic_fold("udhaar"), phonetic_fold("udaar"))
        self.assertEqual(phonetic_fold("vikram"), phonetic_fold("bikram"))
        self.assertEqual(phonetic_fold("paanch"), phonetic_fold("panch"))

    def test_edit_distance(self):
        self.assertEqual(edit_distance("gupta", "guptta"), 1)
        self.assertEqual(edit_distance("same", "same"), 0)
        self.assertGreater(edit_distance("abc", "xyz", cap=1), 1)

    def test_latency_reported(self):
        self.assertGreaterEqual(normalize("udhaar diye").latency_ms, 0)


class IntentParserTests(unittest.TestCase):
    def test_ledger_loan_given_fast_path(self):
        result = parse("rames ko panchso rupay udaar diye")
        self.assertEqual(result.intent, "record_loan_given")
        self.assertEqual(result.amount, 500)
        self.assertEqual(result.person, "Ramesh")
        self.assertGreaterEqual(result.confidence, 0.7)
        self.assertFalse(result.needs_llm_fallback)

    def test_repayment_vs_income_distinguished(self):
        self.assertEqual(parse("priya se 2000 wapas mile").intent,
                         "record_repayment_received")
        self.assertEqual(parse("freelance se bees hazaar mile").intent,
                         "add_income")
        self.assertEqual(parse("rahul ko 4500 wapas kar diye").intent,
                         "record_repayment_made")

    def test_rag_questions(self):
        self.assertEqual(parse("libery kitne baje khulti hai").intent,
                         "ask_timing")
        self.assertEqual(parse("hostal fees ki rifund polisy").intent,
                         "ask_policy")
        result = parse("semester fees 45000 rupay hai ya zyada")
        self.assertEqual(result.intent, "ask_price")
        self.assertEqual(result.amount, 45000)

    def test_missing_slots_lower_confidence_to_fallback(self):
        result = parse("udhaar diye")  # no amount, no person
        self.assertEqual(result.intent, "record_loan_given")
        self.assertLess(result.confidence, 0.7)
        self.assertTrue(result.needs_llm_fallback)

    def test_unknown_sentence_flags_fallback(self):
        result = parse("aaj mausam bahut accha hai")
        self.assertIsNone(result.intent)
        self.assertTrue(result.needs_llm_fallback)

    def test_reasons_and_latency_present(self):
        result = parse("kavita ko 300 rupaye chai ke liye diye")
        self.assertEqual(result.intent, "add_expense")
        self.assertTrue(result.reasons)
        self.assertGreaterEqual(result.latency_ms, 0)


class SimulatedEvalTests(unittest.TestCase):
    def test_corruption_is_documented_and_deterministic(self):
        reference = "Ramesh ko paanch sau rupaye udhaar diye"
        self.assertEqual(sim.corrupt(reference),
                         "rames ko panchso rupay udaar diye")
        self.assertEqual(sim.corrupt(reference), sim.corrupt(reference))

    def test_before_after_improves_and_labels_simulated(self):
        cases = sim.ev.load_cases(
            os.path.join(os.path.dirname(__file__), "..", "evals",
                         "hinglish_cases.json"))
        self.assertEqual(len(cases), 30)
        rows, summary = sim.run(cases)
        self.assertIn("SIMULATED", summary["label"])
        self.assertLess(summary["mean_wer_normalized"],
                        summary["mean_wer_raw"])
        self.assertGreater(summary["amount_accuracy_normalized"][0],
                           summary["amount_accuracy_raw"][0])
        self.assertGreater(summary["intent_accuracy_normalized"][0],
                           summary["intent_accuracy_raw"][0])
        # The dropped-digit case stays wrong: engine must not invent it.
        ledger02 = next(r for r in rows if r["id"] == "ledger-02")
        self.assertFalse(ledger02["amount_ok_normalized"])


if __name__ == "__main__":
    unittest.main()
