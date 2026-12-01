"""Clip-level pitch and energy features for speech audio."""

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal


SAMPLE_RATE = 16_000
FEATURE_NAMES = (
    "pitch_median_hz",
    "pitch_std_hz",
    "voiced_fraction",
    "rms_mean_dbfs",
    "rms_std_dbfs",
    "rms_p95_dbfs",
)


def load_waveform(path: Path) -> np.ndarray:
    """Read a nonempty waveform as mono audio at 16 kHz."""
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = audio.mean(axis=1)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError(f"Expected nonempty, finite audio in {path}")
    if sample_rate != SAMPLE_RATE:
        divisor = gcd(sample_rate, SAMPLE_RATE)
        waveform = signal.resample_poly(waveform, SAMPLE_RATE // divisor, sample_rate // divisor)
    return waveform


def convert_to_mono_16khz(source: Path, target: Path) -> Path:
    """Convert an audio clip to a deterministic 16 kHz mono PCM WAV."""
    waveform = load_waveform(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, waveform, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return target


def extract_features(path: Path) -> dict[str, float]:
    """Summarize a clip's fundamental frequency and RMS energy."""
    waveform = load_waveform(path)
    frame_length = 640  # 40 ms, long enough for multiple cycles at 60 Hz.
    hop_length = 160
    if waveform.size < frame_length:
        waveform = np.pad(waveform, (0, frame_length - waveform.size))
    frames = np.lib.stride_tricks.sliding_window_view(waveform, frame_length)[::hop_length]
    frames = frames - frames.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    energy_db = 20 * np.log10(np.maximum(rms, 1e-6))

    # Estimate pitch only in sufficiently energetic and periodic frames.
    active = energy_db >= max(-55.0, float(energy_db.max()) - 30.0)
    pitches = _frame_pitches(frames[active])
    values = (
        float(np.median(pitches)) if pitches.size else float("nan"),
        float(np.std(pitches)) if pitches.size else float("nan"),
        pitches.size / len(frames),
        float(np.mean(energy_db)),
        float(np.std(energy_db)),
        float(np.percentile(energy_db, 95)),
    )
    return dict(zip(FEATURE_NAMES, values))


def _frame_pitches(frames: np.ndarray) -> np.ndarray:
    if not len(frames):
        return np.array([])

    # Include one lag on either side so peaks at the pitch limits are detectable.
    lags = np.arange(SAMPLE_RATE // 450 - 1, SAMPLE_RATE // 60 + 2)
    length = frames.shape[1]
    fft_length = fft.next_fast_len(2 * length - 1)
    spectrum = fft.rfft(frames, n=fft_length, axis=1)
    correlation = fft.irfft(abs(spectrum) ** 2, n=fft_length, axis=1)[:, lags]
    power = np.pad(np.cumsum(frames**2, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    denominator = np.sqrt(power[:, length - lags] * (power[:, -1:] - power[:, lags]))
    correlation /= np.maximum(denominator, 1e-12)

    centers = correlation[:, 1:-1]
    peaks = (centers > correlation[:, :-2]) & (centers >= correlation[:, 2:])
    strongest = np.max(np.where(peaks, centers, 0), axis=1, keepdims=True)
    # Prefer the first strong peak to avoid reporting a multiple of the period.
    candidates = peaks & (centers >= np.maximum(0.60, 0.90 * strongest))
    voiced = candidates.any(axis=1)
    selected = np.argmax(candidates[voiced], axis=1)
    return SAMPLE_RATE / lags[1:-1][selected]
