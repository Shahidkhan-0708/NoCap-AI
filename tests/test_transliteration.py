import importlib.util
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.speech import normalize, smart_format, transliterate_devanagari
from src.speech.hinglish_normalizer import extract_amounts

_spec = importlib.util.spec_from_file_location(
    "real_audio_eval",
    os.path.join(os.path.dirname(__file__), "..", "evals",
                 "real_audio_eval.py"))
rae = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rae)

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "evals",
                        "real_audio_manifest.json")

# Devanagari in the shape Whisper (language="hi") returns for
# Hinglish sales-call speech. Hand-written samples in that format,
# not transcripts of any specific clip.
SALES_SAMPLES = [
    ("सर हमारी वेबसाइट पर आपको डिस्काउंट मिलेगा",
     "sir hamari website par aapko discount milega"),
    ("मैडम प्रोडक्ट की प्राइस बहुत कम है, डिलीवरी फ्री है",
     "madam product ki price bahut kam hai delivery free hai"),
]

# Devanagari renderings of the 5 scripted manifest sentences, as
# Whisper would plausibly return them. Scoring fixtures only: these
# are not measured Whisper output and claim no real numbers.
DEVANAGARI_TRANSCRIPTS = {
    "real-01": "रमेश को पाँच सौ नहीं सॉरी छह सौ रुपये उधार लिख दो।",
    "real-02": "उम्म कल चार बजे नहीं सॉरी पाँच बजे रैग आर्किटेक्चर "
               "पे मीटिंग रखनी है।",
    "real-03": "आज के लेक्चर नोट्स से तीन मेन एक्शन आइटम्स निकाल "
               "कर समराइज़ कर दो।",
    "real-04": "सुरेश से ढाई हज़ार रुपये जमा हुए हैं, बिल क्लियर "
               "कर देना।",
    "real-05": "मेरा नोकैप एआई का पी95 लेटेंसी बेंचमार्क अभी तक "
               "कम्प्लीट नहीं हुआ है।",
}


class TransliterationTests(unittest.TestCase):
    def test_dictionary_words(self):
        self.assertEqual(transliterate_devanagari("हमारी वेबसाइट"),
                         "hamari website")
        self.assertEqual(transliterate_devanagari("में हैं नहीं"),
                         "mein hain nahi")

    def test_akshara_fallback_with_schwa_deletion(self):
        self.assertEqual(
            transliterate_devanagari("राम किताब दिन घर मदद"),
            "raam kitaab din ghar madad")
        # Medial schwa drops before explicit-vowel akshara, but not
        # before a conjunct cluster.
        self.assertEqual(transliterate_devanagari("समझा"), "samjhaa")
        self.assertEqual(transliterate_devanagari("नमस्ते"), "namaste")
        self.assertEqual(transliterate_devanagari("बाजार"), "baajaar")

    def test_devanagari_digits_and_danda(self):
        self.assertEqual(transliterate_devanagari("५०० रुपये।"),
                         "500 rupaye. ")

    def test_roman_passes_through(self):
        text = "Ramesh ko 500 rupaye udhaar diye"
        self.assertEqual(transliterate_devanagari(text), text)
        self.assertEqual(transliterate_devanagari(""), "")

    def test_sales_samples_normalize(self):
        for raw, expected in SALES_SAMPLES:
            self.assertEqual(normalize(raw).text, expected)

    def test_normalize_reports_transliteration_corrections(self):
        result = normalize("हमारी वेबसाइट")
        self.assertEqual(result.text, "hamari website")
        methods = [c.method for c in result.corrections]
        self.assertEqual(methods, ["transliterate", "transliterate"])

    def test_devanagari_amounts_extract(self):
        self.assertEqual(extract_amounts("पाँच सौ रुपये"), [500])
        self.assertEqual(extract_amounts("ढाई हज़ार रुपये"), [2500])
        self.assertEqual(normalize("पाँच सौ रुपये").amounts, [500])

    def test_smart_format_devanagari_self_correction(self):
        result = smart_format(DEVANAGARI_TRANSCRIPTS["real-02"])
        self.assertEqual(result.time, "paanch baje")
        self.assertEqual(result.self_corrections[0]["old"],
                         "chaar baje")
        self.assertIn("umm", result.removed_fillers)
        self.assertEqual(
            result.clean_text,
            "Kal paanch baje rag architecture pe meeting rakhni hai.")

    def test_smart_format_devanagari_ledger_card(self):
        # Shahid actually spoke a self-correction (500 -> 600).
        result = smart_format(DEVANAGARI_TRANSCRIPTS["real-01"])
        self.assertEqual(result.card(), {
            "intent": "record_loan_given", "entity": "Ramesh",
            "amount": 600, "time": None,
            "clean_text": "Ramesh ko ₹600 udhaar likh do."})


class RealAudioEvalTests(unittest.TestCase):
    def test_manifest_has_five_scripted_sentences(self):
        with open(MANIFEST, encoding="utf-8") as fh:
            cases = json.load(fh)["cases"]
        self.assertEqual([c["id"] for c in cases],
                         [f"real-0{i}" for i in range(1, 6)])
        self.assertEqual(
            cases[0]["reference"],
            "Ramesh ko paanch sau nahi sorry chhe sau rupaye "
            "udhaar likh do.")
        self.assertEqual(cases[0]["expected"]["amount"], 600)
        self.assertIn("self-correction", cases[0]["note"])
        self.assertEqual(cases[1]["expected"]["time"], "paanch baje")
        self.assertEqual(cases[3]["expected"]["amount"], 2500)

    def test_devanagari_transcripts_score_formatted_better(self):
        cases = rae.base.load_cases(MANIFEST)
        transcripts = {k: (v, None)
                       for k, v in DEVANAGARI_TRANSCRIPTS.items()}
        results, summary = rae.run(cases, transcripts)
        self.assertEqual(summary["cases_scored"], 5)
        self.assertEqual(summary["cases_missing"], [])
        # Raw Devanagari vs Roman reference: script mismatch counts.
        self.assertEqual(summary["mean_wer_raw"], 1.0)
        self.assertLess(summary["mean_wer_formatted"], 0.2)
        self.assertEqual(summary["amount_accuracy_formatted"], 1.0)
        self.assertEqual(summary["person_accuracy_formatted"], 1.0)
        self.assertEqual(summary["intent_accuracy_formatted"], 1.0)
        self.assertEqual(summary["time_accuracy_formatted"], 1.0)
        # No stt_ms supplied: latency stays null, never invented.
        self.assertIsNone(summary["stt_ms_p50"])
        self.assertEqual(summary["stt_samples"], 0)
        self.assertIsNotNone(summary["format_ms_p50"])
        by_id = {r["id"]: r for r in results}
        # Formatted deletes the spoken self-correction, so WER vs
        # the as-spoken reference stays above zero by design.
        self.assertAlmostEqual(by_id["real-01"]["wer_formatted"],
                               1 / 3, places=3)
        self.assertEqual(by_id["real-03"]["wer_formatted"], 0.0)

    def test_missing_transcripts_reported_not_dropped(self):
        cases = rae.base.load_cases(MANIFEST)
        results, summary = rae.run(
            cases, {"real-01": (DEVANAGARI_TRANSCRIPTS["real-01"],
                                123.4)})
        self.assertEqual(summary["cases_scored"], 1)
        self.assertEqual(len(summary["cases_missing"]), 4)
        self.assertEqual(summary["stt_ms_p50"], 123.4)
        self.assertEqual(results[0]["stt_ms"], 123.4)


# Actual Groq whisper-large-v3-turbo transcripts of Shahid's 5
# scripted clips (22 Dec 2026), verbatim. These are the real-audio
# failures the contextual corrections were built from.
REAL_TRANSCRIPTS = {
    "real-01": "रमेश को 500 नहीं, सॉरी, 600 रुपे उधा लिखतो",
    "real-02": "कल चार बजे नहीं सॉरी, 5 बजे राग अर्टिटेक्ट पर "
               "मीटिंग रखनी हैं",
    "real-03": "आज के लेक्चर नोट से 3 माई आक्शन टाइप्स निकाल कर "
               "हमरस कर दो",
    "real-04": "सुरे से 2,000 रुपे जमाग हुए हैं, बिल क्लियर कर देना",
    "real-05": "My Nokia PI icon, pre-95 latency benchmark, abita "
               "complete, not yet",
}


class RealAudioFailureTests(unittest.TestCase):
    def test_real_transcripts_formatted(self):
        cases = rae.base.load_cases(MANIFEST)
        transcripts = {k: (v, None) for k, v in REAL_TRANSCRIPTS.items()}
        results, summary = rae.run(cases, transcripts)
        by_id = {r["id"]: r for r in results}
        self.assertEqual(by_id["real-01"]["formatted_text"],
                         "ramesh ko 600 rupaye udhaar likh do")
        self.assertEqual(by_id["real-01"]["card"]["amount"], 600)
        self.assertEqual(by_id["real-02"]["formatted_text"],
                         "kal 5 baje rag architecture par meeting "
                         "rakhni hain")
        # "5 baje" satisfies expected "paanch baje".
        self.assertTrue(by_id["real-02"]["time_ok_formatted"])
        self.assertTrue(by_id["real-02"]["time_ok_raw"])
        self.assertEqual(
            by_id["real-03"]["formatted_text"],
            "aaj ke lecture notes se teen main action items nikal "
            "kar summarize kar do")
        self.assertEqual(by_id["real-03"]["wer_formatted"], 0.0)
        # dhai hazar heard as 2000: unfixable, stays a miss.
        self.assertEqual(by_id["real-04"]["card"]["amount"], 2000)
        self.assertFalse(by_id["real-04"]["amount_ok_formatted"])
        self.assertEqual(by_id["real-04"]["card"]["entity"], "Suresh")
        self.assertEqual(by_id["real-05"]["formatted_text"],
                         "mera nocap ai p95 latency benchmark abhi "
                         "tak complete not yet")
        self.assertLess(summary["mean_wer_formatted"],
                        summary["mean_wer_raw"])
        self.assertEqual(summary["person_accuracy_formatted"], 1.0)
        self.assertEqual(summary["intent_accuracy_formatted"], 1.0)
        self.assertEqual(summary["amount_accuracy_formatted"], 0.5)

    def test_bare_numbers_are_not_currency(self):
        for raw in ("3 main action items nikal kar summarize kar do",
                    "p95 latency benchmark abhi tak complete nahi"):
            result = smart_format(raw)
            self.assertNotIn("₹", result.clean_text)
            self.assertIsNone(result.amount)
        result = smart_format("salary 50000 rupees account me aaye")
        self.assertIn("₹50,000", result.clean_text)
        self.assertEqual(result.amount, 50000)

    def test_context_rules_do_not_fire_without_context(self):
        # Kavita the person, hamara the possessive, raag the music,
        # sure the English word: all survive without their context.
        self.assertEqual(smart_format(
            "Kavita ko 300 rupaye chai ke liye diye").entity, "Kavita")
        self.assertIn("hamara", normalize(
            "hamara ghar bazaar ke paas hai").text)
        self.assertIn("raag", normalize(
            "raag sunna hai kal shaam ko").text)
        self.assertIn("sure", normalize(
            "are you sure se baat karni hai").text)
        # pe 95 with rupaye context is money, not a percentile.
        self.assertNotIn("p95", normalize(
            "pe 95 rupaye bache hain").text)


if __name__ == "__main__":
    unittest.main()
