"""Voice Activity Detection (VAD) pre-processing.

A recording often contains silence, breathing, or background noise around a short
spoken question. This module uses Silero VAD (a small neural VAD that is robust to
noise and code-mixed speech) to detect the speech regions and return a trimmed
clip containing ONLY speech. That makes the downstream ASR call faster, cheaper,
more accurate, and keeps it within the sync endpoint's length limit.

Everything here is local — no Sarvam API calls. Heavy imports (soundfile, scipy,
torch, silero_vad) are deferred so importing this module stays cheap.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from math import gcd

import numpy as np

VAD_SR = 16000  # Silero VAD expects 16 kHz (or 8 kHz) mono


class AudioTooLongError(ValueError):
    """Raised when input exceeds the duration guard (prevents loading a huge file)."""


@dataclass
class VADResult:
    audio_wav: bytes        # trimmed speech as WAV bytes (original sample rate)
    sample_rate: int
    original_seconds: float
    speech_seconds: float
    num_segments: int


_model = None


def _get_model():
    # Loaded once and reused. The model ships with the silero-vad package.
    global _model
    if _model is None:
        from silero_vad import load_silero_vad

        _model = load_silero_vad()
    return _model


def _resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    from scipy.signal import resample_poly

    g = gcd(sr_in, sr_out)
    return resample_poly(audio, sr_out // g, sr_in // g).astype(np.float32)


def extract_speech(
    audio_bytes: bytes, max_seconds: float = 600.0, threshold: float = 0.5
) -> "VADResult | None":
    """Trim `audio_bytes` to only its speech regions.

    Returns a VADResult, or None if no speech is detected. Raises
    AudioTooLongError if the clip is longer than `max_seconds`.
    """
    import soundfile as sf
    import torch
    from silero_vad import get_speech_timestamps

    # Read the header first, so a huge file is rejected before we load samples.
    try:
        with sf.SoundFile(io.BytesIO(audio_bytes)) as f:
            sr = f.samplerate
            original_seconds = len(f) / sr
            if original_seconds > max_seconds:
                raise AudioTooLongError(
                    f"Recording is {original_seconds:.0f}s; the limit is "
                    f"{max_seconds:.0f}s. Trim it, or use Sarvam's Batch STT API."
                )
            audio = f.read(dtype="float32", always_2d=False)
    except AudioTooLongError:
        raise
    except Exception as e:  # unreadable / unsupported container
        raise ValueError(f"Could not decode audio (WAV works best): {e}") from e

    if audio.ndim == 2:  # stereo -> mono
        audio = audio.mean(axis=1)

    # Detect speech on a 16 kHz copy; keep the timestamps in seconds.
    timestamps = get_speech_timestamps(
        torch.from_numpy(_resample(audio, sr, VAD_SR)),
        _get_model(),
        sampling_rate=VAD_SR,
        threshold=threshold,
        min_speech_duration_ms=250,    # ignore sub-250ms blips
        min_silence_duration_ms=400,   # hangover: don't split on natural pauses
        speech_pad_ms=150,             # pad edges so word starts/ends aren't clipped
        return_seconds=True,
    )
    if not timestamps:
        return None

    # Slice the ORIGINAL-quality audio at those times (better for ASR than the 16k copy).
    segments = [audio[int(t["start"] * sr) : int(t["end"] * sr)] for t in timestamps]
    speech = np.concatenate(segments)

    out = io.BytesIO()
    sf.write(out, speech, sr, format="WAV", subtype="PCM_16")
    return VADResult(
        audio_wav=out.getvalue(),
        sample_rate=sr,
        original_seconds=round(original_seconds, 2),
        speech_seconds=round(len(speech) / sr, 2),
        num_segments=len(timestamps),
    )
