"""Audio operations used by the analysis interface."""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq

from change_speed_tone_amp import AmplitudeMode, AmplitudeRule, change_amplitude, change_speed, change_tone
from constants import (
    DEFAULT_SPEED_OVERLAP,
    DEFAULT_SPEED_WINDOW_SIZE,
    DEFAULT_TONE_OVERLAP,
    DEFAULT_TONE_WINDOW_SIZE,
    SEMITONES_PER_OCTAVE,
)
from gui_models import Recording


def mix_frequency(recording: Recording, frequency_hz: float) -> Recording:
    """Multiply a signal by a complex sinusoid to shift its spectrum."""
    if not np.isfinite(frequency_hz):
        raise ValueError("Frequency must be finite.")
    t = np.arange(len(recording.samples)) / recording.sample_rate
    carrier = np.exp(2j * np.pi * frequency_hz * t)
    samples = recording.samples * (carrier if recording.samples.ndim == 1 else carrier[:, None])
    return Recording(f"{recording.name} [mixed {frequency_hz:g} Hz]", "derived", np.real(samples), recording.sample_rate)


def phase_slope_frequency(phase_radians: np.ndarray, sample_rate: float) -> float:
    """Estimate frequency from the least-squares slope of unwrapped phase."""
    if len(phase_radians) < 2:
        raise ValueError("Select at least two phase points.")
    x = np.arange(len(phase_radians), dtype=float) / sample_rate
    slope = np.polyfit(x, np.unwrap(phase_radians), 1)[0]
    return float(slope / (2 * np.pi))


def filtered_copy(recording: Recording, low_hz: float | None, high_hz: float | None, order: int = 4) -> Recording:
    """Apply an SOS Butterworth filter and return a copy."""
    fs = recording.sample_rate
    nyquist = fs / 2
    if low_hz is None and high_hz is None:
        raise ValueError("Enter at least one cutoff frequency.")
    if low_hz is not None and high_hz is not None:
        if not 0 < low_hz < high_hz < nyquist:
            raise ValueError(f"Band bounds must satisfy 0 < low < high < {nyquist:g} Hz.")
        cutoff, kind = (low_hz, high_hz), "bandpass"
    elif low_hz is not None:
        if not 0 < low_hz < nyquist:
            raise ValueError(f"Cutoff must be between 0 and {nyquist:g} Hz.")
        cutoff, kind = low_hz, "highpass"
    else:
        if not 0 < high_hz < nyquist:
            raise ValueError(f"Cutoff must be between 0 and {nyquist:g} Hz.")
        cutoff, kind = high_hz, "lowpass"
    samples = signal.sosfiltfilt(signal.butter(order, cutoff, btype=kind, fs=fs, output="sos"), recording.samples, axis=0)
    return Recording(f"{recording.name} [filtered]", "derived", samples, fs)


def transform(recording: Recording, semitones: float = 0, speed: float = 1, gain: float = 1) -> Recording:
    """Apply tone, speed, then amplitude changes to a recording copy."""
    samples = recording.samples
    if semitones:
        ratio = 2 ** (semitones / SEMITONES_PER_OCTAVE)
        window_size = min(DEFAULT_TONE_WINDOW_SIZE, max(2, int(len(samples) / max(1.0, ratio))))
        samples = change_tone(samples, semitones, window_size=window_size, overlap=DEFAULT_TONE_OVERLAP)
    if speed != 1:
        window_size = min(DEFAULT_SPEED_WINDOW_SIZE, max(2, int(len(samples) / max(1.0, speed))))
        samples = change_speed(samples, speed, window_size=window_size, overlap=DEFAULT_SPEED_OVERLAP)
    if gain != 1:
        samples = change_amplitude(samples, [AmplitudeRule(mode=AmplitudeMode.LINEAR, amount=gain)], sample_rate=recording.sample_rate)
    return Recording(f"{recording.name} [transformed]", "derived", samples, recording.sample_rate)


def correlation(recording: Recording, clip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return raw cross-correlation and lag in seconds."""
    target = recording.mono
    source = clip if clip.ndim == 1 else clip.mean(axis=1)
    values = signal.correlate(target, source, mode="full", method="fft")
    lag = signal.correlation_lags(len(target), len(source), mode="full") / recording.sample_rate
    return lag, values
