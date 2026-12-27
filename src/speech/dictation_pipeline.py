"""2-pass smart dictation pipeline (zero API, stdlib only).

How dictation feels instant and still ends up clean:

- Pass 1 (while speaking): every partial transcript goes through the
  local normalizer only -- microseconds, well under the 15 ms budget
  -- and is shown as-is. No filler removal, no rewriting: the user
  sees their words appear.
- Pass 2 (on a >=350 ms pause, from VadGate speech segments): the
  smart_formatter rewrites the utterance -- fillers out, self-
  corrections resolved to the final value, ₹/punctuation, and a
  structured card. It runs on a worker thread.
- Barge-in: if the user starts speaking again while Pass 2 is still
  running, the rewrite is cancelled immediately and its result is
  discarded -- stale formatting must never overwrite newer speech.
  Cancel latency (speech onset -> worker acknowledged) is measured,
  because that is the number that decides whether barge-in feels
  instant.

The worker checks the cancel event between small work slices. The
formatter itself takes a few ms locally; ``pass2_delay_ms`` exists
so tests/evals can simulate a slower Pass 2 (e.g. a future LLM
rewrite) and measure cancel behaviour deterministically. It defaults
to 0 and simulated delays are labelled as such wherever reported.
"""
import threading
import time
from dataclasses import dataclass, field

from .hinglish_normalizer import normalize
from .smart_formatter import smart_format
from .vad_gate import VadGate

PAUSE_TRIGGER_MS = 350
PASS1_BUDGET_MS = 15.0


@dataclass
class Pass1Result:
    text: str                 # normalized partial, shown live
    latency_ms: float = 0.0
    within_budget: bool = True

    def as_dict(self):
        return {"text": self.text,
                "latency_ms": round(self.latency_ms, 3),
                "within_budget": self.within_budget}


@dataclass
class Pass2Outcome:
    status: str               # "completed" | "cancelled"
    result: object = None     # SmartFormatResult when completed
    latency_ms: float = 0.0   # worker run time until done/cancelled
    cancel_latency_ms: object = None  # onset -> ack, when cancelled

    def as_dict(self):
        return {"status": self.status,
                "result": self.result.as_dict() if self.result else None,
                "latency_ms": round(self.latency_ms, 3),
                "cancel_latency_ms": (round(self.cancel_latency_ms, 3)
                                      if self.cancel_latency_ms is not None
                                      else None)}


def pause_triggers(segments, pause_ms=PAUSE_TRIGGER_MS):
    """Times (s) where a >=pause_ms gap between speech segments ends
    an utterance and Pass 2 should fire: the moment the pause has
    lasted pause_ms after a segment ends."""
    triggers = []
    ordered = sorted(segments)
    for (_, end), (next_start, _) in zip(ordered, ordered[1:]):
        if (next_start - end) * 1000 >= pause_ms:
            triggers.append(round(end + pause_ms / 1000, 3))
    return triggers


class DictationPipeline:
    """Pass 1 partials + pause-triggered Pass 2 with barge-in cancel."""

    def __init__(self, pause_ms=PAUSE_TRIGGER_MS, pass2_delay_ms=0.0,
                 vad_gate=None):
        self.pause_ms = pause_ms
        self.pass2_delay_ms = pass2_delay_ms
        self.vad_gate = vad_gate or VadGate()
        self._cancel = threading.Event()
        self._worker = None
        self._outcome = None
        self._cancel_requested_at = None
        self._lock = threading.Lock()

    # -- Pass 1 ---------------------------------------------------------
    def submit_partial(self, raw_text):
        """Normalize one partial transcript for live display."""
        start = time.perf_counter()
        text = normalize(raw_text).text
        latency = (time.perf_counter() - start) * 1000
        return Pass1Result(text=text, latency_ms=latency,
                           within_budget=latency < PASS1_BUDGET_MS)

    # -- Pass 2 ---------------------------------------------------------
    def on_pause(self, raw_text):
        """Start Pass 2 on a worker thread; returns immediately."""
        with self._lock:
            self._cancel = threading.Event()
            self._outcome = None
            self._cancel_requested_at = None
            cancel = self._cancel
            self._worker = threading.Thread(
                target=self._run_pass2, args=(raw_text, cancel),
                daemon=True, name="dictation-pass2")
            self._worker.start()

    def _run_pass2(self, raw_text, cancel):
        start = time.perf_counter()
        # Simulated slow rewrite, in 1 ms slices so cancel is prompt.
        # With the default delay of 0 this loop does not run and the
        # real formatter below is the whole Pass 2 cost.
        deadline = start + self.pass2_delay_ms / 1000
        while time.perf_counter() < deadline:
            if cancel.is_set():
                self._finish(cancel, start, result=None)
                return
            time.sleep(0.001)
        if cancel.is_set():
            self._finish(cancel, start, result=None)
            return
        result = smart_format(raw_text)
        if cancel.is_set():
            self._finish(cancel, start, result=None)
            return
        self._finish(cancel, start, result=result)

    def _finish(self, cancel, start, result):
        now = time.perf_counter()
        cancelled = result is None
        cancel_latency = None
        if cancelled and self._cancel_requested_at is not None:
            cancel_latency = (now - self._cancel_requested_at) * 1000
        with self._lock:
            # Ignore a stale worker finishing after a newer on_pause.
            if cancel is not self._cancel:
                return
            self._outcome = Pass2Outcome(
                status="cancelled" if cancelled else "completed",
                result=result,
                latency_ms=(now - start) * 1000,
                cancel_latency_ms=cancel_latency)

    def on_speech_start(self):
        """Barge-in: cancel a running Pass 2. Returns cancel latency
        in ms once the worker acknowledges, or None if Pass 2 was
        not running (already finished / never started)."""
        with self._lock:
            worker, cancel = self._worker, self._cancel
            if worker is None or not worker.is_alive():
                return None
            self._cancel_requested_at = time.perf_counter()
            cancel.set()
        worker.join(timeout=2.0)
        with self._lock:
            outcome = self._outcome
        return outcome.cancel_latency_ms if outcome else None

    def wait_pass2(self, timeout=5.0):
        """Block until Pass 2 finishes; returns Pass2Outcome or None."""
        with self._lock:
            worker = self._worker
        if worker is not None:
            worker.join(timeout=timeout)
        with self._lock:
            return self._outcome

    # -- synchronous convenience (evals, tests) -------------------------
    def process(self, raw_text, segments=None):
        """Pass 1 + Pass 2 for one utterance, plus pause triggers
        derived from VadGate segments when provided."""
        pass1 = self.submit_partial(raw_text)
        self.on_pause(raw_text)
        outcome = self.wait_pass2()
        return {
            "pass1": pass1.as_dict(),
            "pass2": outcome.as_dict() if outcome else None,
            "pause_triggers_s": pause_triggers(segments, self.pause_ms)
            if segments else [],
        }

    def segments_for_wav(self, path):
        """VadGate speech segments for a WAV clip (pause detection)."""
        return self.vad_gate.process_wav(path).segments
