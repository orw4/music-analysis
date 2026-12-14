"""Audio tone and speed operations.

``change_tone`` resamples short, windowed grains and overlap-adds them to keep
the recording's duration fixed while changing pitch. Integer PCM input is
converted to normalized floating point; floating point input keeps its
amplitude scale.

``change_speed`` overlap-adds short, unresampled grains to change the duration
while approximately preserving pitch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Sequence, TypeAlias

import numpy as np

WindowSpec: TypeAlias = str | tuple | np.ndarray
AmplitudeFunction: TypeAlias = Callable[[np.ndarray], np.ndarray]


class ToneMode(Enum):
    """Choose how ``tone_value_change`` is interpreted by ``change_tone``."""

    MULTIPLIER = "multiplier"
    HALF_TONES_NUMBER = "half_tones_number"


class AmplitudeMode(Enum):
    """Built-in amplitude transformations for ``change_amplitude``."""

    LINEAR = "linear"
    LOGARITHMIC = "logarithmic"


@dataclass(frozen=True)
class AmplitudeRange:
    """Amplitude interval with a transformation that overrides the global one."""

    minimum: float
    maximum: float
    amount: float = 1.0
    mode: AmplitudeMode = AmplitudeMode.LOGARITHMIC
    function: AmplitudeFunction | None = None


@dataclass(frozen=True)
class FrequencyFilter:
    """Frequency band and amplitude transformation for advanced processing."""

    low_hz: float | None
    high_hz: float | None
    amount: float = 1.0
    mode: AmplitudeMode = AmplitudeMode.LOGARITHMIC
    window: WindowSpec = "hann"
    function: AmplitudeFunction | None = None


def change_tone(
    record: np.ndarray,
    tone_value_change: float = 0,
    tone_mode: ToneMode = ToneMode.HALF_TONES_NUMBER,
    window_size: int = 2048,
    window: WindowSpec = "hann",
    overlap: float = 0.75,
) -> np.ndarray:
    """
    Change the pitch while keeping the recording's duration and sample count.

    Returns mono input as a 1D array and multichannel input as a 2D array with
    the same channel layout; the result uses floating-point samples.

    Parameters
    ----------
    record - np.ndarray
        Mono audio shaped ``(samples,)`` or multichannel audio shaped ``(samples,
        channels)``.
    tone_value_change - float
        Value interpreted according to ``tone_mode``; it must be positive in
        multiplier mode and may be negative in half-tone mode if its
        conversion produces a representable multiplier.
    tone_mode - ToneMode
        ``ToneMode.MULTIPLIER`` uses ``tone_value_change`` directly;
        ``ToneMode.HALF_TONES_NUMBER`` converts it to
        ``2 ** (tone_value_change / 12)``.
    window_size - int
        Number of samples in each processing window.
    window - WindowSpec
        SciPy window name or tuple, or a NumPy array of length ``window_size``; ``"rect"`` aliases SciPy's ``"boxcar"`` window.
    overlap - float
        Fraction of overlap between 0 inclusive and 1 exclusive.

    Returns
    -------
    np.ndarray: Floating-point audio with the input's sample count and channel
        layout.

    Notes
    -----
    By default, ``tone_value_change`` is 0 and ``tone_mode`` is
    ``ToneMode.HALF_TONES_NUMBER``, so the pitch is unchanged.
    When the effective multiplier is above 1, it cannot exceed the recording's
    sample count divided by ``window_size``.
    In multiplier mode, values above 1 raise pitch and values below 1 lower
    it; for example, 2.0 is one octave up. A half-tone number of 12 is one
    octave up, -12 is one octave down, and 0 leaves pitch unchanged.
    The function Fourier-resamples each windowed grain and overlap-adds the
    grains. Fourier resampling assumes each grain is periodic, which can affect
    grain edges. Defaults are a 2048-sample Hann window and 75% overlap.
    """
    _validate_record(record)
    multiplier = _convert_tone_value_to_multiplier(tone_value_change, tone_mode)
    _validate_window_settings(window_size, overlap)
    if multiplier > 1:
        _validate_compression_limit(multiplier, len(record), window_size)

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


def change_speed(
    record: np.ndarray,
    speed_multiplier: float = 1,
    window_size: int = 2048,
    window: WindowSpec = "hann",
    overlap: float = 0.75,
) -> np.ndarray:
    """
    Change playback speed while approximately preserving pitch.

    Returns mono input as a 1D array and multichannel input as a 2D array with
    the same channel layout. The result uses floating-point samples.

    Parameters
    ----------
    record - np.ndarray
        Mono audio shaped ``(samples,)`` or multichannel audio shaped
        ``(samples, channels)``.
    speed_multiplier - float
        Playback speed multiplier; values above 1 speed up and shorten the
        recording, while values below 1 slow it down and lengthen it.
    window_size - int
        Number of samples in each processing window.
    window - WindowSpec
        SciPy window name or tuple, or a NumPy array of length ``window_size``;
        ``"rect"`` aliases SciPy's ``"boxcar"`` window.
    overlap - float
        Fraction of overlap between 0 inclusive and 1 exclusive.

    Returns
    -------
    np.ndarray
        Floating-point audio with approximately
        ``round(input_samples / speed_multiplier)`` samples and the input's
        channel layout.

    Notes
    -----
    The algorithm copies grains without resampling them. It advances through
    the input by ``speed_multiplier`` times the output hop, then overlap-adds
    each grain at a fixed output hop. This keeps the pitch within each grain
    unchanged, though overlaps can produce audible artifacts, especially when
    slowing down. When ``speed_multiplier`` is above 1, it cannot exceed the
    recording's sample count divided by ``window_size``. Named windows require
    SciPy.
    """
    _validate_record(record)
    speed = _validate_speed_multiplier(speed_multiplier)
    _validate_window_settings(window_size, overlap)
    if speed > 1:
        _validate_compression_limit(speed, len(record), window_size)

    float_record = _convert_record_to_float(record)
    was_mono = float_record.ndim == 1
    channels = float_record[:, np.newaxis] if was_mono else float_record
    analysis_window = _make_window(window, window_size, channels.dtype)

    output_length = max(1, round(len(channels) / speed))
    synthesis_hop = max(1, int(window_size * (1.0 - float(overlap))))
    analysis_hop = synthesis_hop * speed
    shifted = _overlap_add_time_scaled_grains(
        channels,
        analysis_window,
        output_length,
        synthesis_hop,
        analysis_hop,
    )
    return shifted[:, 0] if was_mono else shifted


def change_amplitude(
    record: np.ndarray,
    amount: float = 1.0,
    mode: AmplitudeMode = AmplitudeMode.LOGARITHMIC,
    custom_function: AmplitudeFunction | None = None,
    amplitude_ranges: Sequence[AmplitudeRange] | None = None,
    sample_rate: float | None = None,
    filter_order: int = 129,
    filters: Sequence[FrequencyFilter] | None = None,
) -> np.ndarray:
    """
    Modify audio amplitude while preserving the input duration and channels.

    Returns mono input as a 1D array and multichannel input as a 2D array with
    the same channel layout. The result uses floating-point samples.

    Parameters
    ----------
    record - np.ndarray
        Mono audio shaped ``(samples,)`` or multichannel audio shaped
        ``(samples, channels)``.
    amount - float
        Linear gain in linear mode or positive curve strength in logarithmic
        mode; ignored when ``custom_function`` is provided.
    mode - AmplitudeMode
        Selects linear gain or the default logarithmic amplitude curve.
    custom_function - AmplitudeFunction | None
        Optional function mapping an array of absolute sample amplitudes to a
        same-shaped array of nonnegative amplitudes; it overrides ``mode`` and
        ``amount``.
    amplitude_ranges - Sequence[AmplitudeRange] | None
        Optional non-overlapping amplitude intervals whose rules override the
        global transformation. Each interval is ``[minimum, maximum)``.
    sample_rate - float | None
        Audio sample rate in Hz; required when ``filters`` are supplied.
    filter_order - int
        Odd number of FIR filter coefficients used for each frequency band.
    filters - Sequence[FrequencyFilter] | None
        Optional advanced frequency-band rules, applied after the global and
        amplitude-range transformations. Each rule sets its own frequency
        limits, filter window, and amplitude transformation.

    Returns
    -------
    np.ndarray
        Floating-point audio with the input's shape and channel layout.

    Notes
    -----
    The logarithmic curve maps magnitude ``x`` to
    ``log1p(amount * x) / log1p(amount)`` and restores the original sign. It
    leaves silence and magnitude 1 unchanged. A custom function receives
    nonnegative magnitudes; its output must have the same shape and contain
    only finite, nonnegative values. Frequency filters use SciPy FIR filters
    designed with each rule's selected window. Amplitude ranges are measured
    from absolute input sample values after integer PCM normalization; floating
    point inputs keep their original scale. The result is not clipped, so a
    gain above 1 can produce values outside the usual audio range. Nonlinear
    mappings can add frequency components, and overlapping frequency filters
    can interact.
    """
    _validate_record(record)
    _validate_amplitude_mode(mode)
    _validate_amplitude_function(custom_function, "custom_function")
    if custom_function is None:
        _validate_amplitude_amount(amount, mode, "amount")
    _validate_amplitude_ranges(amplitude_ranges)

    float_record = _convert_record_to_float(record)
    was_mono = float_record.ndim == 1
    channels = float_record[:, np.newaxis] if was_mono else float_record
    result = _apply_amplitude_transform(
        channels,
        mode,
        amount,
        custom_function,
        amplitude_ranges,
    )

    if filters:
        _validate_frequency_filters(filters, sample_rate, filter_order)
        result = _apply_frequency_filters(
            channels,
            result,
            mode,
            amount,
            custom_function,
            amplitude_ranges,
            sample_rate,
            filter_order,
            filters,
        )

    return result[:, 0] if was_mono else result


def _validate_amplitude_mode(mode: AmplitudeMode) -> None:
    """Check that an amplitude mode is a supported enum value.

    Parameters
    ----------
    mode - AmplitudeMode
        Mode selected for a built-in amplitude curve.

    Returns
    -------
    None
        No value is returned; unsupported modes raise an exception.
    """
    if not isinstance(mode, AmplitudeMode):
        raise TypeError("mode must be an AmplitudeMode enum value")


def _validate_amplitude_amount(
    amount: float,
    mode: AmplitudeMode,
    parameter_name: str,
) -> None:
    """Check a linear gain or logarithmic curve strength.

    Parameters
    ----------
    amount - float
        Gain or curve strength to validate.
    mode - AmplitudeMode
        Determines whether zero is allowed.
    parameter_name - str
        Name used in any validation error.

    Returns
    -------
    None
        No value is returned; invalid amounts raise an exception.
    """
    if isinstance(amount, (bool, np.bool_)) or not isinstance(
        amount, (int, float, np.integer, np.floating),
    ):
        raise TypeError(f"{parameter_name} must be a real number")
    value = float(amount)
    if not np.isfinite(value):
        raise ValueError(f"{parameter_name} must be finite")
    if mode is AmplitudeMode.LINEAR and value < 0:
        raise ValueError(f"{parameter_name} must be nonnegative in linear mode")
    if mode is AmplitudeMode.LOGARITHMIC and value <= 0:
        raise ValueError(
            f"{parameter_name} must be greater than 0 in logarithmic mode",
        )


def _validate_amplitude_function(
    function: AmplitudeFunction | None,
    parameter_name: str,
) -> None:
    """Check that an optional amplitude transformation is callable.

    Parameters
    ----------
    function - AmplitudeFunction | None
        User-provided amplitude mapping or None.
    parameter_name - str
        Name used in any validation error.

    Returns
    -------
    None
        No value is returned; a non-callable function raises an exception.
    """
    if function is not None and not callable(function):
        raise TypeError(f"{parameter_name} must be callable or None")


def _validate_amplitude_ranges(
    amplitude_ranges: Sequence[AmplitudeRange] | None,
) -> None:
    """Validate amplitude intervals and ensure that they do not overlap.

    Parameters
    ----------
    amplitude_ranges - tuple[AmplitudeRange, ...] | None
        Optional amplitude-specific transformation rules.

    Returns
    -------
    None
        No value is returned; invalid or overlapping rules raise an exception.
    """
    if amplitude_ranges is None:
        return
    if not isinstance(amplitude_ranges, Sequence) or isinstance(
        amplitude_ranges, (str, bytes),
    ):
        raise TypeError("amplitude_ranges must be a sequence of AmplitudeRange values")
    if any(not isinstance(rule, AmplitudeRange) for rule in amplitude_ranges):
        raise TypeError("each amplitude range must be an AmplitudeRange")

    for rule in amplitude_ranges:
        if not _is_finite_real(rule.minimum) or not _is_finite_real(rule.maximum):
            raise ValueError("amplitude range boundaries must be finite numbers")
        if rule.minimum < 0 or rule.maximum <= rule.minimum:
            raise ValueError(
                "amplitude ranges must have minimum >= 0 and maximum > minimum",
            )
        _validate_amplitude_mode(rule.mode)
        _validate_amplitude_function(rule.function, "AmplitudeRange.function")
        if rule.function is None:
            _validate_amplitude_amount(rule.amount, rule.mode, "AmplitudeRange.amount")

    sorted_ranges = sorted(amplitude_ranges, key=lambda rule: rule.minimum)
    previous_maximum = -np.inf
    for rule in sorted_ranges:
        if rule.minimum < previous_maximum:
            raise ValueError("amplitude_ranges must not overlap")
        previous_maximum = rule.maximum


def _apply_amplitude_transform(
    samples: np.ndarray,
    mode: AmplitudeMode,
    amount: float,
    function: AmplitudeFunction | None,
    amplitude_ranges: Sequence[AmplitudeRange] | None,
) -> np.ndarray:
    """
    Apply a built-in or custom amplitude mapping and optional range rules.

    Parameters
    ----------
    samples - np.ndarray
        Audio samples whose magnitudes will be transformed.
    mode - AmplitudeMode
        Built-in transformation used outside amplitude ranges.
    amount - float
        Gain or logarithmic curve strength used outside amplitude ranges.
    function - AmplitudeFunction | None
        Optional custom transformation used outside amplitude ranges.
    amplitude_ranges - Sequence[AmplitudeRange] | None
        Rules that override the global mapping for selected magnitudes.

    Returns
    -------
    np.ndarray
        Transformed samples with the input shape and signs.
    """
    magnitudes = np.abs(samples)
    transformed = _map_amplitude(magnitudes, mode, amount, function).copy()

    if amplitude_ranges is not None:
        for rule in amplitude_ranges:
            selected = (magnitudes >= rule.minimum) & (magnitudes < rule.maximum)
            if np.any(selected):
                transformed[selected] = _map_amplitude(
                    magnitudes[selected],
                    rule.mode,
                    rule.amount,
                    rule.function,
                )

    return np.copysign(transformed, samples)


def _map_amplitude(
    magnitude: np.ndarray,
    mode: AmplitudeMode,
    amount: float,
    function: AmplitudeFunction | None,
) -> np.ndarray:
    """
    Map nonnegative magnitudes and validate a custom function's result.

    Parameters
    ----------
    magnitude - np.ndarray
        Nonnegative sample magnitudes.
    mode - AmplitudeMode
        Built-in linear or logarithmic mapping.
    amount - float
        Gain or curve strength for the selected mode.
    function - AmplitudeFunction | None
        Optional custom mapping, which overrides the built-in mode.

    Returns
    -------
    np.ndarray
        Mapped, nonnegative magnitudes with the input shape.
    """
    if function is not None:
        mapped = np.asarray(function(magnitude))
        if mapped.shape != magnitude.shape:
            raise ValueError("custom amplitude functions must preserve array shape")
        if mapped.dtype.kind not in "iuf" or not np.all(np.isfinite(mapped)):
            raise ValueError("custom amplitude functions must return finite real values")
        if np.any(mapped < 0):
            raise ValueError("custom amplitude functions must return nonnegative values")
        return mapped.astype(magnitude.dtype, copy=False)

    if mode is AmplitudeMode.LINEAR:
        return magnitude * float(amount)
    return np.log1p(float(amount) * magnitude) / np.log1p(float(amount))


def _validate_frequency_filters(
    filters: Sequence[FrequencyFilter],
    sample_rate: float | None,
    filter_order: int,
) -> None:
    """Validate frequency-band rules and their sample-rate-dependent settings.

    Parameters
    ----------
    filters - tuple[FrequencyFilter, ...]
        Frequency-band modifications to validate.
    sample_rate - float | None
        Sample rate in Hz, required when filters are present.
    filter_order - int
        Odd FIR coefficient count of at least 3.

    Returns
    -------
    None
        No value is returned; invalid filter settings raise an exception.
    """
    if not isinstance(filters, Sequence) or isinstance(filters, (str, bytes)):
        raise TypeError("filters must be a sequence of FrequencyFilter values")
    if not filters:
        return
    if not _is_finite_real(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and greater than 0 when filters are used")
    if isinstance(filter_order, (bool, np.bool_)) or not isinstance(
        filter_order, (int, np.integer),
    ):
        raise TypeError("filter_order must be an odd integer")
    if filter_order < 3 or filter_order % 2 == 0:
        raise ValueError("filter_order must be an odd integer of at least 3")

    nyquist = float(sample_rate) / 2.0
    for rule in filters:
        if not isinstance(rule, FrequencyFilter):
            raise TypeError("each filter must be a FrequencyFilter")
        if rule.low_hz is None and rule.high_hz is None:
            raise ValueError("a frequency filter must set low_hz, high_hz, or both")
        if rule.low_hz is not None and not _is_finite_real(rule.low_hz):
            raise ValueError("filter low_hz must be a finite number or None")
        if rule.high_hz is not None and not _is_finite_real(rule.high_hz):
            raise ValueError("filter high_hz must be a finite number or None")
        low = 0.0 if rule.low_hz is None else float(rule.low_hz)
        high = nyquist if rule.high_hz is None else float(rule.high_hz)
        if low < 0 or high <= low or high > nyquist:
            raise ValueError("filter frequencies must satisfy 0 <= low < high <= Nyquist")
        if low == 0 and high == nyquist:
            raise ValueError("a frequency filter must select less than the full frequency range")
        if rule.high_hz is not None and high == nyquist:
            raise ValueError("high_hz must be below Nyquist; use None for the Nyquist limit")
        _validate_amplitude_mode(rule.mode)
        _validate_amplitude_function(rule.function, "FrequencyFilter.function")
        if rule.function is None:
            _validate_amplitude_amount(rule.amount, rule.mode, "FrequencyFilter.amount")


def _is_finite_real(value: object) -> bool:
    """
    Check whether a value is a finite, non-boolean real number.

    Parameters
    ----------
    value - object
        Value to check.

    Returns
    -------
    bool
        True when the value is a finite real number and False otherwise.
    """
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and bool(np.isfinite(value))
    )


def _apply_frequency_filters(
    record: np.ndarray,
    base_result: np.ndarray,
    mode: AmplitudeMode,
    amount: float,
    custom_function: AmplitudeFunction | None,
    amplitude_ranges: Sequence[AmplitudeRange] | None,
    sample_rate: float,
    filter_order: int,
    filters: Sequence[FrequencyFilter],
) -> np.ndarray:
    """
    Replace the global transformation within each selected frequency band.

    Parameters
    ----------
    record - np.ndarray
        Floating-point audio shaped ``(samples, channels)``.
    base_result - np.ndarray
        Result after the global amplitude and amplitude-range transformations.
    mode - AmplitudeMode
        Global built-in transformation.
    amount - float
        Global gain or logarithmic curve strength.
    custom_function - AmplitudeFunction | None
        Optional global custom amplitude mapping.
    amplitude_ranges - Sequence[AmplitudeRange] | None
        Global amplitude-specific overrides.
    sample_rate - float
        Audio sample rate in Hz.
    filter_order - int
        Number of coefficients in each FIR filter.
    filters - Sequence[FrequencyFilter]
        Frequency bands and their transformation rules.

    Returns
    -------
    np.ndarray
        Audio with the frequency-band transformations applied.
    """
    try:
        from scipy.signal import fftconvolve, firwin
    except ImportError as exc:
        raise ImportError("Frequency-band amplitude changes require SciPy") from exc

    result = base_result.copy()
    for rule in filters:
        low = 0.0 if rule.low_hz is None else float(rule.low_hz)
        high = float(sample_rate) / 2.0 if rule.high_hz is None else float(rule.high_hz)
        if rule.low_hz is None or low == 0:
            cutoff = high
            pass_zero: bool | str = True
        elif rule.high_hz is None:
            cutoff = low
            pass_zero = False
        else:
            cutoff = [low, high]
            pass_zero = "bandpass"

        try:
            coefficients = firwin(
                filter_order,
                cutoff,
                window=rule.window,
                pass_zero=pass_zero,
                fs=sample_rate,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid frequency filter window or cutoffs: {rule!r}") from exc

        band = np.column_stack(
            [fftconvolve(record[:, channel], coefficients, mode="same")
             for channel in range(record.shape[1])]
        )
        global_band = _apply_amplitude_transform(
            band,
            mode,
            amount,
            custom_function,
            amplitude_ranges,
        )
        filtered_band = _apply_amplitude_transform(
            band,
            rule.mode,
            rule.amount,
            rule.function,
            None,
        )
        result += filtered_band - global_band
    return result


def _validate_speed_multiplier(speed_multiplier: float) -> float:
    """Validate and convert a playback speed multiplier.

    Parameters
    ----------
    speed_multiplier - float
        Positive finite factor for changing playback speed.

    Returns
    -------
    float
        The validated multiplier as a Python float.
    """
    if isinstance(speed_multiplier, (bool, np.bool_)) or not isinstance(
            speed_multiplier, (int, float, np.integer, np.floating),
    ):
        raise TypeError("speed_multiplier must be a real number")
    speed = float(speed_multiplier)
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("speed_multiplier must be finite and greater than 0")
    return speed


def _validate_compression_limit(
    compression_factor: float,
    sample_count: int,
    window_size: int,
) -> None:
    """Ensure compression leaves at least one window of output samples.

    Parameters
    ----------
    compression_factor - float
        Factor by which the output sample count is reduced.
    sample_count - int
        Number of samples in the input recording.
    window_size - int
        Minimum output sample count, measured in samples.

    Returns
    -------
    None
        No value is returned; an excessive factor raises an exception.
    """
    maximum_factor = sample_count / window_size
    if compression_factor > maximum_factor:
        raise ValueError(
            "compression factor must be no greater than the recording's "
            "sample count divided by window_size",
        )


def _overlap_add_time_scaled_grains(
    record: np.ndarray,
    window: np.ndarray,
    output_length: int,
    synthesis_hop: int,
    analysis_hop: float,
) -> np.ndarray:
    """
    Build a time-scaled signal from fixed-position, unresampled grains.

    Parameters
    ----------
    record - np.ndarray
        Floating-point audio shaped ``(samples, channels)``.
    window - np.ndarray
        Window values applied to each grain.
    output_length - int
        Number of samples in the output.
    synthesis_hop - int
        Distance in output samples between consecutive grains.
    analysis_hop - float
        Distance in input samples between consecutive grains.

    Returns
    -------
    np.ndarray
        Time-scaled audio shaped ``(output_length, channels)``.
    """
    window_size, channel_count = len(window), record.shape[1]
    padding = window_size + synthesis_hop
    output = np.zeros(
        (output_length + 2 * padding, channel_count), dtype=record.dtype,
    )
    weight_sum = np.zeros(output_length + 2 * padding, dtype=record.dtype)
    timeline_start = padding
    frame_index = 0

    while True:
        output_start = frame_index * synthesis_hop - window_size // 2
        if output_start >= output_length:
            break
        padded_output_start = timeline_start + output_start
        expected_input_start = round(frame_index * analysis_hop) - window_size // 2
        frame = _extract_padded_frame(record, expected_input_start, window_size)
        output_slice = slice(padded_output_start, padded_output_start + window_size)
        output[output_slice] += frame * window[:, np.newaxis]
        weight_sum[output_slice] += window ** 2
        frame_index += 1

    output_region = slice(timeline_start, timeline_start + output_length)
    weights = weight_sum[output_region]
    result = np.zeros((output_length, channel_count), dtype=record.dtype)
    covered = weights > np.finfo(weights.dtype).eps
    result[covered] = output[output_region][covered] / weights[covered, np.newaxis]
    return result


def _validate_record(record: np.ndarray) -> None:
    """Check that a recording is a nonempty mono or multichannel array.

    Parameters
    ----------
    record - np.ndarray
        Audio samples shaped ``(samples,)`` or ``(samples, channels)``.

    Returns
    -------
    None
        No value is returned; invalid input raises an exception.
    """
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


def _convert_tone_value_to_multiplier(
    tone_value_change: float,
    tone_mode: ToneMode,
) -> float:
    """Validate a tone value and convert it to a positive multiplier.

    Parameters
    ----------
    tone_value_change - float
        Finite multiplier or half-tone number.
    tone_mode - ToneMode
        Selects multiplier or half-tone-number interpretation.

    Returns
    -------
    float
        Positive finite pitch multiplier.
    """
    if not isinstance(tone_mode, ToneMode):
        raise TypeError("tone_mode must be a ToneMode enum value")
    if isinstance(tone_value_change, (bool, np.bool_)) or not isinstance(
        tone_value_change, (int, float, np.integer, np.floating),
    ):
        raise TypeError("tone_value_change must be a real number")
    value = float(tone_value_change)
    if not np.isfinite(value):
        raise ValueError("tone_value_change must be finite")

    if tone_mode is ToneMode.MULTIPLIER:
        multiplier = value
        if multiplier <= 0:
            raise ValueError(
                "tone_value_change must be greater than 0 in multiplier mode",
            )
    else:
        try:
            multiplier = math.pow(2.0, value / 12.0)
        except OverflowError as exc:
            raise ValueError("half-tone number is too large to represent") from exc
        if multiplier == 0:
            raise ValueError("half-tone number is too small to represent")
    return multiplier


def _validate_window_settings(window_size: int, overlap: float) -> None:
    """Check the window size and overlap fraction.

    Parameters
    ----------
    window_size - int
        Number of samples in each window; must be at least 2.
    overlap - float
        Window overlap fraction in the range from 0 inclusive to 1 exclusive.

    Returns
    -------
    None
        No value is returned; invalid settings raise an exception.
    """
    if isinstance(window_size, (bool, np.bool_)) or not isinstance(
            window_size, (int, np.integer),
    ):
        raise TypeError("window_size must be an integer number of samples")
    if window_size < 2:
        raise ValueError("window_size must be at least 2 samples")
    if isinstance(overlap, (bool, np.bool_)) or not isinstance(
            overlap, (int, float, np.integer, np.floating),
    ):
        raise TypeError("overlap must be a number between 0 and 1")
    if not np.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("overlap must be greater than or equal to 0 and less than 1")


def _convert_record_to_float(record: np.ndarray) -> np.ndarray:
    """
    Convert audio to floating point, normalizing integer PCM samples.

    Parameters
    ----------
    record - np.ndarray
        Valid mono or multichannel audio array.

    Returns
    -------
    np.ndarray
        Floating-point audio with the same shape as the input.
    """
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
    """
    Create or validate a window with the requested length.

    Parameters
    ----------
    window - WindowSpec
        SciPy window name or tuple, or a one-dimensional NumPy window array.
    window_size - int
        Required number of window samples.
    dtype - np.dtype
        Numeric dtype used for the returned window values.

    Returns
    -------
    np.ndarray
        Finite, nonzero window values shaped ``(window_size,)``.
    """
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
            raise ImportError(
                "Creating named windows requires the 'scipy' package",
            ) from exc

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
    """
    Choose a grain hop based on the shorter of the input and output grains.

    Parameters
    ----------
    window_size - int
        Number of samples in an input grain.
    grain_length - int
        Number of samples in a resampled grain.
    overlap - float
        Fraction of overlap between 0 inclusive and 1 exclusive.

    Returns
    -------
    int
        Hop size in samples, with a minimum of 1.
    """
    shortest_grain = min(window_size, grain_length)
    return max(1, int(shortest_grain * (1.0 - float(overlap))))


def _overlap_add_grains(
    record: np.ndarray,
    analysis_window: np.ndarray,
    grain_length: int,
    hop_size: int,
) -> np.ndarray:
    """
    Resample, center, overlap, and normalize windowed grains.

    Parameters
    ----------
    record - np.ndarray
        Floating-point audio shaped ``(samples, channels)``.
    analysis_window - np.ndarray
        Window applied to each input grain.
    grain_length - int
        Number of samples in each resampled grain.
    hop_size - int
        Distance in samples between consecutive input grains.

    Returns
    -------
    np.ndarray
        Pitch-shifted audio shaped like ``record``.
    """
    sample_count, channel_count = record.shape
    window_size = len(analysis_window)
    padding = window_size + grain_length + hop_size

    output = np.zeros(
        (sample_count + 2 * padding, channel_count), dtype=record.dtype,
    )
    weight_sum = np.zeros(sample_count + 2 * padding, dtype=record.dtype)

    synthesis_window = _fft_resample(analysis_window, grain_length)
    first_start = -(window_size // 2)
    stop_start = sample_count + window_size // 2 + 1

    for frame_start in range(first_start, stop_start, hop_size):
        frame = _extract_padded_frame(record, frame_start, window_size)
        windowed_frame = frame * analysis_window[:, np.newaxis]
        shifted_frame = _fft_resample(windowed_frame, grain_length)

        # Resampling shortens grains for tone up and lengthens them for tone down.
        contribution = shifted_frame * synthesis_window[:, np.newaxis]
        frame_weights = synthesis_window ** 2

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
            "use a window with nonzero values across its length or increase overlap",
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
    """
    Copy a frame and fill any out-of-recording samples with zeros.

    Parameters
    ----------
    record - np.ndarray
        Source audio shaped ``(samples, channels)``.
    frame_start - int
        Starting sample position of the frame in the source.
    frame_length - int
        Number of samples to copy.

    Returns
    -------
    np.ndarray
        Frame shaped ``(frame_length, channels)``.
    """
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


def _fft_resample(samples: np.ndarray, output_length: int) -> np.ndarray:
    """
    Resample a window or audio frame along its first axis using the FFT.

    Parameters
    ----------
    samples - np.ndarray
        One-dimensional data or 1D/2D audio samples to resample.
    output_length - int
        Required number of samples along axis 0.

    Returns
    -------
    np.ndarray
        Fourier-resampled data with ``output_length`` samples along axis 0.

    Notes
    -----
    SciPy's Fourier resampler adjusts the sample count by truncating or
    zero-padding the FFT. It assumes the input is periodic.
    """
    from scipy.signal import resample

    return resample(samples, output_length, axis=0)
