"""Pure Python WAV sound-effect synthesizer for the Titanic Streamlit UI."""

import base64
import io
import math
import random
import struct
import wave

SAMPLE_RATE = 22050


def _encode_wav(samples: list[float]) -> str:
    """Convert normalized [-1.0, 1.0] float samples into a base64-encoded WAV string."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        frames = bytearray()
        for s in samples:
            clamped = max(-1.0, min(1.0, s))
            frames.extend(struct.pack("<h", int(clamped * 32767)))
        wf.writeframes(bytes(frames))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_select_sound_b64() -> str:
    """Short, crisp UI selection chime (~90 ms)."""
    duration = 0.09
    n_samples = int(SAMPLE_RATE * duration)
    samples = []
    for i in range(n_samples):
        t = i / SAMPLE_RATE
        env = math.exp(-30.0 * t)
        freq = 660.0 if t < 0.04 else 880.0
        val = 0.45 * env * math.sin(2.0 * math.pi * freq * t)
        samples.append(val)
    return _encode_wav(samples)


def generate_win_sound_b64() -> str:
    """Uplifting ascending major-chord fanfare for Survived (~0.9 s)."""
    notes = [523.25, 659.25, 783.99, 1046.50]  # C5, E5, G5, C6
    note_dur = 0.14
    tail_dur = 0.35
    total_dur = note_dur * len(notes) + tail_dur
    n_samples = int(SAMPLE_RATE * total_dur)
    samples = [0.0] * n_samples

    for idx, freq in enumerate(notes):
        start_idx = int(idx * note_dur * SAMPLE_RATE)
        dur = note_dur + (tail_dur if idx == len(notes) - 1 else 0.12)
        len_samples = int(dur * SAMPLE_RATE)
        for j in range(len_samples):
            if start_idx + j >= n_samples:
                break
            t = j / SAMPLE_RATE
            env = min(1.0, t / 0.01) * math.exp(-5.5 * t)
            tone = (
                0.7 * math.sin(2.0 * math.pi * freq * t)
                + 0.25 * math.sin(2.0 * math.pi * (freq * 2.0) * t)
            )
            samples[start_idx + j] += 0.35 * env * tone

    return _encode_wav(samples)


def generate_crash_sound_b64() -> str:
    """Dramatic low impact & descending crash sound for Did Not Survive (~1.0 s)."""
    duration = 1.0
    n_samples = int(SAMPLE_RATE * duration)
    rng = random.Random(42)
    samples = []
    lp_noise = 0.0
    for i in range(n_samples):
        t = i / SAMPLE_RATE
        # Impact noise burst (low-passed)
        raw_noise = rng.uniform(-1.0, 1.0)
        lp_noise = 0.85 * lp_noise + 0.15 * raw_noise
        noise_env = math.exp(-4.5 * t)

        # Low descending thud
        freq = 160.0 * math.exp(-1.6 * t) + 45.0
        thud_env = math.exp(-3.2 * t)
        thud = math.sin(2.0 * math.pi * freq * t)

        val = 0.55 * noise_env * lp_noise + 0.45 * thud_env * thud
        samples.append(val)

    return _encode_wav(samples)
