"""Own deterministic speech engine: zero API, stdlib only.

Pipeline: VadGate (drop silence/noise frames locally) ->
hinglish_normalizer.normalize (fix predictable Hinglish ASR errors) ->
intent_slot_parser.parse (intent + amount/person slots + confidence;
low confidence is flagged for LLM fallback instead of guessed).

Dictation: DictationPipeline shows Pass 1 partials live (<15 ms
local) and, on a >=350 ms pause, runs smart_formatter as Pass 2 --
filler removal, self-correction resolution, ₹/punctuation and a
structured card -- cancellable instantly on barge-in.
"""
from .dictation_pipeline import DictationPipeline, pause_triggers
from .hinglish_normalizer import (
    extract_amounts, normalize, transliterate_devanagari)
from .intent_slot_parser import parse
from .smart_formatter import smart_format
from .vad_gate import GateResult, VadGate

__all__ = ["VadGate", "GateResult", "normalize", "extract_amounts",
           "transliterate_devanagari", "parse", "smart_format",
           "DictationPipeline", "pause_triggers"]
