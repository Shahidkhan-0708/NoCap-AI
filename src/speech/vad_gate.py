"""Local voice-activity gate: drop silence/noise frames before any API call.

Zero-API, stdlib-only energy VAD over 16-bit PCM audio:

- Audio is split into fixed frames (default 20 ms).
- A noise floor is estimated from the quietest frames of the clip
  (10th-percentile frame RMS), so a fan/hum baseline does not count as
  speech just because it is loud in absolute terms.
- A frame is speech when its RMS exceeds the noise floor by
  ``threshold_db`` (default 8 dB) and an absolute floor, so digital
  silence never triggers.
- Hangover: a few frames after speech ends are kept, so word tails and
  short pauses inside a sentence are not clipped. This is the same
  signal a barge-in detector needs: speech onset while TTS is playing.

Silero VAD is optional: if the ``silero_vad`` package (and torch) happen
to be installed and ``backend="auto"``/``"silero"`` is requested, it is
tried first; on any import/runtime failure the gate falls back to the
energy detector and says so in ``GateResult.backend_used``. The energy
path is the default and the one covered by tests; no Silero accuracy is
claimed anywhere.

Why own this instead of sending everything to a cloud STT: silence and
fan noise are most of a real room recording. Gating locally cuts the
audio (and therefore latency and cost) sent downstream, and gives a
deterministic, testable onset signal for barge-in.
"""
import math
import struct
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

# Absolute RMS floor (int16 scale): below this a frame is silence even if
# the estimated noise floor is near zero.
ABS_RMS_FLOOR = 120.0


@dataclass
class GateResult:
    backend_used: str            # "energy" or "silero"
    sample_rate: int
    frame_ms: int
    frames_total: int
    frames_kept: int
    frames_dropped: int
    noise_floor_rms: float
    threshold_rms: float
    speech_ratio: float          # kept / total
    segments: list = field(default_factory=list)  # [(start_s, end_s), ...]
    latency_ms: float = 0.0      # local processing time for this clip

    def as_dict(self):
        return {
            "backend_used": self.backend_used,
            "sample_rate": self.sample_rate,
            "frame_ms": self.frame_ms,
            "frames_total": self.frames_total,
            "frames_kept": self.frames_kept,
            "frames_dropped": self.frames_dropped,
            "noise_floor_rms": round(self.noise_floor_rms, 1),
            "threshold_rms": round(self.threshold_rms, 1),
            "speech_ratio": round(self.speech_ratio, 4),
            "segments": [[round(a, 3), round(b, 3)] for a, b in self.segments],
            "latency_ms": round(self.latency_ms, 3),
        }


def frame_rms(samples):
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


class VadGate:
    """Energy VAD with adaptive noise floor and hangover."""

    def __init__(self, frame_ms=20, threshold_db=8.0, hangover_frames=5,
                 backend="energy"):
        if frame_ms <= 0:
            raise ValueError("frame_ms must be positive")
        if backend not in ("energy", "auto", "silero"):
            raise ValueError(f"unknown backend: {backend!r}")
        self.frame_ms = frame_ms
        self.threshold_db = threshold_db
        self.hangover_frames = hangover_frames
        self.backend = backend

    # -- public API -----------------------------------------------------
    def process_pcm(self, samples, sample_rate):
        """Gate mono int16 samples. Returns GateResult (no audio copy)."""
        start = time.perf_counter()
        if self.backend in ("auto", "silero"):
            result = self._try_silero(samples, sample_rate)
            if result is not None:
                result.latency_ms = (time.perf_counter() - start) * 1000
                return result
            # Fall through to energy; backend_used will say "energy".
        result = self._energy_gate(samples, sample_rate)
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result

    def process_wav(self, path):
        samples, sample_rate = read_wav_mono16(path)
        return self.process_pcm(samples, sample_rate)

    def kept_samples(self, samples, sample_rate):
        """Return (speech_samples, GateResult): gated audio for downstream."""
        result = self.process_pcm(samples, sample_rate)
        frame_len = max(1, int(sample_rate * self.frame_ms / 1000))
        kept = []
        for seg_start, seg_end in result.segments:
            kept.extend(samples[int(seg_start * sample_rate):
                                int(seg_end * sample_rate)])
        # Segments already include hangover; frame_len kept for clarity
        # in case callers want frame-aligned output later.
        _ = frame_len
        return kept, result

    # -- energy backend -------------------------------------------------
    def _energy_gate(self, samples, sample_rate):
        frame_len = max(1, int(sample_rate * self.frame_ms / 1000))
        frames = [samples[i:i + frame_len]
                  for i in range(0, len(samples), frame_len)]
        rms_values = [frame_rms(f) for f in frames]
        noise_floor = _percentile(rms_values, 10)
        threshold = max(ABS_RMS_FLOOR,
                        noise_floor * (10 ** (self.threshold_db / 20)))

        speech = [rms > threshold for rms in rms_values]
        # Hangover: keep N frames after each speech frame.
        kept = list(speech)
        countdown = 0
        for i, is_speech in enumerate(speech):
            if is_speech:
                countdown = self.hangover_frames
            elif countdown > 0:
                kept[i] = True
                countdown -= 1

        segments = []
        seg_start = None
        for i, is_kept in enumerate(kept):
            if is_kept and seg_start is None:
                seg_start = i
            if not is_kept and seg_start is not None:
                segments.append((seg_start * self.frame_ms / 1000,
                                 i * self.frame_ms / 1000))
                seg_start = None
        if seg_start is not None:
            segments.append((seg_start * self.frame_ms / 1000,
                             len(kept) * self.frame_ms / 1000))

        frames_kept = sum(kept)
        return GateResult(
            backend_used="energy",
            sample_rate=sample_rate,
            frame_ms=self.frame_ms,
            frames_total=len(frames),
            frames_kept=frames_kept,
            frames_dropped=len(frames) - frames_kept,
            noise_floor_rms=noise_floor,
            threshold_rms=threshold,
            speech_ratio=(frames_kept / len(frames)) if frames else 0.0,
            segments=segments,
        )

    # -- optional Silero backend ---------------------------------------
    def _try_silero(self, samples, sample_rate):
        """Best-effort Silero VAD; returns None to fall back to energy.

        Requires the optional ``silero_vad`` package and torch, neither of
        which is a project dependency. Any failure (not installed, wrong
        sample rate, API change) returns None rather than raising, and
        the caller reports backend_used="energy" honestly.
        """
        try:
            import torch  # noqa: F401  (optional, not a dependency)
            from silero_vad import get_speech_timestamps, load_silero_vad
        except Exception:
            return None
        if sample_rate not in (8000, 16000):
            return None
        try:
            model = load_silero_vad()
            audio = torch.tensor(samples, dtype=torch.float32) / 32768.0
            stamps = get_speech_timestamps(
                audio, model, sampling_rate=sample_rate)
        except Exception:
            return None
        frame_len = max(1, int(sample_rate * self.frame_ms / 1000))
        frames_total = math.ceil(len(samples) / frame_len) if samples else 0
        segments = [(s["start"] / sample_rate, s["end"] / sample_rate)
                    for s in stamps]
        kept_s = sum(b - a for a, b in segments)
        frames_kept = min(frames_total,
                          int(kept_s * 1000 / self.frame_ms))
        return GateResult(
            backend_used="silero",
            sample_rate=sample_rate,
            frame_ms=self.frame_ms,
            frames_total=frames_total,
            frames_kept=frames_kept,
            frames_dropped=frames_total - frames_kept,
            noise_floor_rms=0.0,   # Silero does not expose a noise floor
            threshold_rms=0.0,
            speech_ratio=(frames_kept / frames_total) if frames_total else 0.0,
            segments=segments,
        )


def read_wav_mono16(path):
    """Read a 16-bit PCM WAV as mono int16 samples (stdlib wave only)."""
    with wave.open(str(Path(path)), "rb") as src:
        params = src.getparams()
        raw = src.readframes(params.nframes)
    if params.sampwidth != 2:
        raise ValueError(
            f"only 16-bit PCM WAV supported, got sampwidth={params.sampwidth}; "
            "convert first (ffmpeg -i in.m4a -ac 1 -ar 16000 out.wav)")
    samples = list(struct.unpack(f"<{len(raw) // 2}h", raw))
    if params.nchannels > 1:
        mono = []
        for i in range(0, len(samples) - params.nchannels + 1,
                       params.nchannels):
            mono.append(int(sum(samples[i:i + params.nchannels])
                            / params.nchannels))
        samples = mono
    return samples, params.framerate
