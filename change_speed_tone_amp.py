"""Audio tone and speed operations.

``change_tone`` resamples short, windowed grains and overlap-adds them to keep
the recording's duration fixed while changing pitch. Integer PCM input is
converted to normalized floating point; floating point input keeps its
amplitude scale.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np

WindowSpec: TypeAlias = str | tuple | np.ndarray


def change_tone(
    record: np.ndarray,
    tone_multiplier: float,
    window_size: int = 2048,
    window: WindowSpec = "hann",
    overlap: float = 0.75,
) -> np.ndarray:
    """Shift pitch while keeping the recording's duration and sample count.

    ``tone_multiplier`` above 1 raises the pitch (2.0 is one octave up); a
    value between 0 and 1 lowers it (0.5 is one octave down). Multichannel
    arrays use shape ``(samples, channels)`` and retain their channel layout.

    ``window`` may be a SciPy window name, a SciPy window specification tuple
    (for example, ``("gaussian", std)``), or a one-dimensional NumPy window
    array of length ``window_size``. ``"rect"`` is accepted as an alias for
    SciPy's ``"boxcar"`` window. ``overlap`` is a fraction from 0 inclusive to
    1 exclusive. Defaults are a 2048-sample Hann window and 75% overlap.

    The returned array is floating point. Linear interpolation is used
    temporarily to resample each grain; a better resampler is a TODO.
    """
    _validate_record(record)
    multiplier = _validate_tone_multiplier(tone_multiplier)
    _validate_window_settings(window_size, overlap)

    float_record = _convert_record_to_float(record)
    was_mono = float_record.ndim == 1
    channels = float_record[:, np.newaxis] if was_mono else float_record

    analysis_window = _make_window(window, window_size, channels.dtype)
    grain_length = max(1, round(window_size / multiplier))
    hop_size = _calculate_hop_size(window_size, grain_length, overlap)

    shifted = _overlap_add_grains(
        channels,
        analysis_window,
        grain_length,
        hop_size,
    )
    return shifted[:, 0] if was_mono else shifted


def _validate_record(record: np.ndarray) -> None:
    if not isinstance(record, np.ndarray):
        raise TypeError("record must be a NumPy array")
    if record.ndim not in (1, 2):
        raise ValueError("record must be mono (1D) or multichannel (2D) audio")
    if record.size == 0:
        raise ValueError("record must contain at least one sample")
    if record.dtype.kind not in "iuf":
        raise TypeError("record must contain real numeric samples")
    if record.dtype.kind == "f" and not np.all(np.isfinite(record)):
        raise ValueError("record must contain only finite samples")


def _validate_tone_multiplier(tone_multiplier: float) -> float:
    if isinstance(tone_multiplier, (bool, np.bool_)) or not isinstance(
        tone_multiplier, (int, float, np.integer, np.floating)
    ):
        raise TypeError("tone_multiplier must be a real number")
    multiplier = float(tone_multiplier)
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("tone_multiplier must be finite and greater than 0")
    return multiplier


def _validate_window_settings(window_size: int, overlap: float) -> None:
    if isinstance(window_size, (bool, np.bool_)) or not isinstance(
        window_size, (int, np.integer)
    ):
        raise TypeError("window_size must be an integer number of samples")
    if window_size < 2:
        raise ValueError("window_size must be at least 2 samples")
    if isinstance(overlap, (bool, np.bool_)) or not isinstance(
        overlap, (int, float, np.integer, np.floating)
    ):
        raise TypeError("overlap must be a number between 0 and 1")
    if not np.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("overlap must be greater than or equal to 0 and less than 1")


def _convert_record_to_float(record: np.ndarray) -> np.ndarray:
    """Use floating point for overlap-add and normalize integer PCM input."""
    float_dtype = np.float64 if record.dtype.itemsize > 4 else np.float32

    if record.dtype.kind == "i":
        limits = np.iinfo(record.dtype)
        full_scale = float(max(abs(limits.min), limits.max + 1))
        return record.astype(float_dtype) / full_scale
    if record.dtype.kind == "u":
        limits = np.iinfo(record.dtype)
        midpoint = float(limits.max + 1) / 2.0
        return (record.astype(float_dtype) - midpoint) / midpoint
    return record.astype(float_dtype, copy=False)


def _make_window(
    window: WindowSpec,
    window_size: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Return a checked window array of the requested length."""
    if isinstance(window, np.ndarray):
        if window.ndim != 1:
            raise ValueError("a NumPy window must be one-dimensional")
        if len(window) != window_size:
            raise ValueError("a NumPy window must have length equal to window_size")
        if window.dtype.kind not in "iuf":
            raise TypeError("a NumPy window must contain real numeric values")
        values = window.astype(dtype, copy=False)
    else:
        if not isinstance(window, (str, tuple)):
            raise TypeError("window must be a SciPy window name, tuple, or NumPy array")
        try:
            from scipy.signal.windows import get_window
        except ImportError as exc:
            raise ImportError("Creating named windows requires the 'scipy' package") from exc

        specification = "boxcar" if window == "rect" else window
        try:
            values = np.asarray(
                get_window(specification, window_size, fftbins=False),
                dtype=dtype,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid SciPy window specification: {window!r}") from exc

    if not np.all(np.isfinite(values)):
        raise ValueError("window values must all be finite")
    if not np.any(values != 0):
        raise ValueError("window must not be all zeros")
    return values


def _calculate_hop_size(window_size: int, grain_length: int, overlap: float) -> int:
    """Choose a hop that leaves no gaps in the shorter grain."""
    shortest_grain = min(window_size, grain_length)
    return max(1, int(shortest_grain * (1.0 - float(overlap))))


def _overlap_add_grains(
    record: np.ndarray,
    analysis_window: np.ndarray,
    grain_length: int,
    hop_size: int,
) -> np.ndarray:
    """Resample, center, overlap, and normalize all grains."""
    sample_count, channel_count = record.shape
    window_size = len(analysis_window)
    padding = window_size + grain_length + hop_size

    output = np.zeros(
        (sample_count + 2 * padding, channel_count), dtype=record.dtype
    )
    weight_sum = np.zeros(sample_count + 2 * padding, dtype=record.dtype)

    synthesis_window = _resample_to_length(analysis_window, grain_length)
    first_start = -(window_size // 2)
    stop_start = sample_count + window_size // 2 + 1

    for frame_start in range(first_start, stop_start, hop_size):
        frame = _extract_padded_frame(record, frame_start, window_size)
        windowed_frame = frame * analysis_window[:, np.newaxis]
        shifted_frame = _resample_to_length(windowed_frame, grain_length)

        # Resampling shortens grains for tone up and lengthens them for tone down.
        contribution = shifted_frame * synthesis_window[:, np.newaxis]
        frame_weights = synthesis_window**2

        # Keep each grain centered at its original position on the timeline.
        output_start = frame_start + (window_size - grain_length) // 2
        output_slice_start = padding + output_start
        output_slice = slice(output_slice_start, output_slice_start + grain_length)

        output[output_slice] += contribution
        weight_sum[output_slice] += frame_weights

    original_region = slice(padding, padding + sample_count)
    original_weights = weight_sum[original_region]
    if np.any(original_weights <= 0):
        raise ValueError(
            "the chosen window and overlap leave samples uncovered; "
            "use a window with nonzero values across its length or increase overlap"
        )

    # Trim the assembled signal at the boundaries to restore the input length.
    # Individual grains are neither duplicated nor cut before overlap-add.
    normalized = output[original_region] / original_weights[:, np.newaxis]
    return normalized


def _extract_padded_frame(
    record: np.ndarray,
    frame_start: int,
    frame_length: int,
) -> np.ndarray:
    """Copy one frame, filling samples beyond the recording with zeros."""
    frame = np.zeros((frame_length, record.shape[1]), dtype=record.dtype)
    source_start = max(frame_start, 0)
    source_end = min(frame_start + frame_length, len(record))

    if source_start < source_end:
        frame_start_in_recording = source_start - frame_start
        frame_end_in_recording = frame_start_in_recording + source_end - source_start
        frame[frame_start_in_recording:frame_end_in_recording] = record[
            source_start:source_end
        ]
    return frame


def _resample_to_length(samples: np.ndarray, output_length: int) -> np.ndarray:
    """Linearly interpolate a 1D window or a 1D/2D sample frame to a new length."""
    input_length = len(samples)
    if input_length == output_length:
        return samples.copy()
    if input_length == 1:
        return np.repeat(samples, output_length, axis=0)

    if output_length == 1:
        positions = np.array([(input_length - 1) / 2.0])
    else:
        positions = np.linspace(0, input_length - 1, num=output_length)

    # TODO choose better resampling
    left = np.floor(positions).astype(np.intp)
    right = np.minimum(left + 1, input_length - 1)
    fraction = positions - left

    if samples.ndim == 2:
        fraction = fraction[:, np.newaxis]
    return samples[left] * (1.0 - fraction) + samples[right] * fraction
