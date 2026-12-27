import importlib.util
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.speech import DictationPipeline, pause_triggers, smart_format
from src.speech.smart_formatter import (
    indian_grouping, remove_fillers, resolve_self_corrections)

_spec = importlib.util.spec_from_file_location(
    "dictation_eval",
    os.path.join(os.path.dirname(__file__), "..", "evals",
                 "dictation_eval.py"))
dev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dev)


class SmartFormatterTests(unittest.TestCase):
    def test_amount_self_correction_keeps_final_only(self):
        result = smart_format(
            "umm Ramesh ko paanch sau nahi sorry chhe sau rupaye "
            "udhaar diye yaar")
        self.assertEqual(result.clean_text,
                         "Ramesh ko ₹600 udhaar diye.")
        self.assertEqual(result.card(), {
            "intent": "record_loan_given", "entity": "Ramesh",
            "amount": 600, "time": None,
            "clean_text": "Ramesh ko ₹600 udhaar diye."})
        self.assertEqual(result.self_corrections[0]["old"], 500)
        self.assertEqual(result.self_corrections[0]["new"], 600)
        self.assertIn("umm", result.removed_fillers)
        self.assertIn("yaar", result.removed_fillers)

    def test_time_self_correction_and_amount_not_hour(self):
        result = smart_format(
            "meeting kal 5 baje nahi sorry shaam 6 baje hai")
        self.assertEqual(result.time, "shaam 6 baje")
        self.assertIsNone(result.amount)  # 6 is an hour, not ₹6
        self.assertEqual(result.clean_text,
                         "Meeting kal shaam 6 baje hai.")

    def test_person_and_date_self_correction(self):
        result = smart_format(
            "Ramesh ko nahi sorry Rahul ko paanch sau rupaye udhaar diye")
        self.assertEqual(result.entity, "Rahul")
        result = smart_format("class kal nahi sorry parso kitne baje hai")
        self.assertEqual(result.normalized_text,
                         "class parso kitne baje hai")
        self.assertTrue(result.clean_text.endswith("?"))

    def test_bare_nahi_correction_vs_plain_negation(self):
        result = smart_format("bijli ka bill 1,250 nahi 1,350 rupaye "
                              "bhar diya")
        self.assertEqual(result.amount, 1350)
        # Plain negation has no matching slot: "nahi" must survive.
        result = smart_format("paise nahi chahiye")
        self.assertEqual(result.normalized_text, "paise nahi chahiye")
        self.assertEqual(result.self_corrections, [])

    def test_mera_matlab_marker_not_eaten_as_filler(self):
        result = smart_format(
            "Sunita aunty se teen hazaar mera matlab chaar hazaar "
            "rupaye udhaar liye")
        self.assertEqual(result.amount, 4000)
        self.assertEqual(result.entity, "Sunita")

    def test_fillers_removed_meaningful_words_kept(self):
        text, removed = remove_fillers(
            "woh kya kehte hain matlab salary aaye")
        self.assertEqual(text, "salary aaye")
        self.assertEqual(removed, ["woh kya kehte hain", "matlab"])
        result = smart_format("arre matlab library kitne baje khulti hai")
        self.assertEqual(result.clean_text,
                         "Library kitne baje khulti hai?")

    def test_indian_currency_grouping(self):
        self.assertEqual(indian_grouping(500), "500")
        self.assertEqual(indian_grouping(2500), "2,500")
        self.assertEqual(indian_grouping(100000), "1,00,000")
        self.assertEqual(indian_grouping(1234567), "12,34,567")
        result = smart_format("Amit ko ek lakh rupaye loan diya hai")
        self.assertIn("₹1,00,000", result.clean_text)

    def test_resolve_self_corrections_direct(self):
        text, records = resolve_self_corrections(
            "paanch sau nahi sorry chhe sau")
        self.assertEqual(text, "chhe sau")
        self.assertEqual(records[0]["slot"], "amount")


class DictationPipelineTests(unittest.TestCase):
    def test_pass1_partial_fast_and_unrewritten(self):
        pipeline = DictationPipeline()
        result = pipeline.submit_partial("umm rames ko panchso")
        self.assertEqual(result.text, "umm ramesh ko paanch sau")
        self.assertTrue(result.within_budget)
        self.assertLess(result.latency_ms, 15.0)

    def test_pause_triggers_350ms(self):
        segments = [(0.0, 1.0), (1.2, 2.0), (3.0, 4.0)]
        # 200 ms gap: no trigger. 1000 ms gap: trigger at 2.0+0.35.
        self.assertEqual(pause_triggers(segments), [2.35])
        self.assertEqual(pause_triggers([(0.0, 1.0)]), [])
        self.assertEqual(pause_triggers([]), [])

    def test_pass2_completes_on_pause(self):
        pipeline = DictationPipeline()
        outcome = pipeline.process(
            "umm Ramesh ko paanch sau nahi sorry chhe sau rupaye "
            "udhaar diye", segments=[(0.0, 1.0), (2.0, 3.0)])
        self.assertEqual(outcome["pause_triggers_s"], [1.35])
        self.assertEqual(outcome["pass2"]["status"], "completed")
        self.assertEqual(
            outcome["pass2"]["result"]["clean_text"],
            "Ramesh ko ₹600 udhaar diye.")

    def test_barge_in_cancels_pass2_and_measures_latency(self):
        # Simulated slow Pass 2 so the cancel window is deterministic.
        pipeline = DictationPipeline(pass2_delay_ms=200)
        pipeline.on_pause("umm ramesh ko paanch sau rupaye udhaar diye")
        time.sleep(0.02)
        cancel_ms = pipeline.on_speech_start()
        self.assertIsNotNone(cancel_ms)
        self.assertLess(cancel_ms, 50.0)
        outcome = pipeline.wait_pass2()
        self.assertEqual(outcome.status, "cancelled")
        self.assertIsNone(outcome.result)
        self.assertIsNotNone(outcome.cancel_latency_ms)

    def test_barge_in_without_running_pass2_is_none(self):
        pipeline = DictationPipeline()
        self.assertIsNone(pipeline.on_speech_start())
        pipeline.on_pause("library kitne baje khulti hai")
        self.assertEqual(pipeline.wait_pass2().status, "completed")
        self.assertIsNone(pipeline.on_speech_start())


class DictationEvalTests(unittest.TestCase):
    def test_simulated_eval_improves_and_labels_simulated(self):
        cases = dev.load_cases(os.path.join(
            os.path.dirname(__file__), "..", "evals",
            "dictation_cases.json"))
        self.assertEqual(len(cases), 15)
        rows, summary = dev.run(cases)
        self.assertIn("SIMULATED", summary["label"])
        self.assertLess(summary["mean_wer_pass2"],
                        summary["mean_wer_raw"])
        self.assertEqual(summary["self_correction_accuracy"], (1.0, 10))
        self.assertGreater(summary["amount_accuracy_pass2"][0],
                           summary["amount_accuracy_raw"][0])
        self.assertEqual(summary["pass1_within_budget"], 15)
        self.assertEqual(summary["barge_in_trials"], 20)
        self.assertLess(summary["barge_in_cancel_ms_p95"], 50.0)


if __name__ == "__main__":
    unittest.main()
