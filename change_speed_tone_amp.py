"""Audio tone and speed operations.

``change_tone`` resamples short, windowed grains and overlap-adds them to keep
the recording's duration fixed while changing pitch. Integer PCM input is
converted to normalized floating point; floating point input keeps its
amplitude scale.

``change_speed`` overlap-adds short, unresampled grains to change the duration
while approximately preserving pitch.

``change_amplitude`` applies ordered amplitude rules to whole recordings or
selected amplitude, frequency, and time regions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence, TypeAlias

import numpy as np
from constants import *

WindowSpec: TypeAlias = str | tuple | np.ndarray
AmplitudeFunction: TypeAlias = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class AmplitudeRange:
    """Inclusive lower and exclusive upper amplitude bounds for a rule.

    Parameters
    ----------
    minimum - float
        Inclusive lower amplitude bound.
    maximum - float
        Exclusive upper amplitude bound.
    unit - AmplitudeRangeUnit
        Whether the bounds are absolute magnitudes or percentages of the
        original recording's peak magnitude.
    """

    minimum: float
    maximum: float
    unit: AmplitudeRangeUnit = DEFAULT_AMPLITUDE_RANGE_UNIT


@dataclass(frozen=True)
class FrequencyRange:
    """Lower and upper frequency bounds in Hz for a rule.

    Parameters
    ----------
    low_hz - float
        Inclusive lower frequency bound.
    high_hz - float
        Exclusive upper frequency bound.
    """

    low_hz: float
    high_hz: float


@dataclass(frozen=True)
class TimeRange:
    """Inclusive start and exclusive end for a rule's time condition.

    Parameters
    ----------
    start - float
        Inclusive start, in the selected unit.
    end - float
        Exclusive end, in the selected unit.
    unit - TimeUnit
        Whether the boundaries are sample indices or seconds.
    """

    start: float
    end: float
    unit: TimeUnit = DEFAULT_TIME_UNIT


@dataclass(frozen=True)
class AmplitudeRule:
    """One amplitude transformation and its optional combined conditions.

    Parameters
    ----------
    mode - AmplitudeMode
        Built-in linear or logarithmic transformation.
    amount - float
        Gain for linear mode or positive curve strength for logarithmic mode.
    custom_function - AmplitudeFunction | None
        Optional function that receives and returns the signed sample array;
        when supplied, it replaces the built-in transformation.
    amplitude_range - AmplitudeRange | None
        Optional amplitude condition measured on the current audio.
    frequency_range - FrequencyRange | None
        Optional frequency band to process or exclude.
    time_range - TimeRange | None
        Optional time interval to process.
    exclude_frequency_range - bool
        If true, process frequencies outside ``frequency_range``.
    filter_window - WindowSpec
        SciPy FIR-design window used when a frequency range is set.
    """

    mode: AmplitudeMode = DEFAULT_AMPLITUDE_MODE
    amount: float = DEFAULT_AMPLITUDE_AMOUNT
    custom_function: AmplitudeFunction | None = DEFAULT_AMPLITUDE_FUNCTION
    amplitude_range: AmplitudeRange | None = None
    frequency_range: FrequencyRange | None = None
    time_range: TimeRange | None = None
    exclude_frequency_range: bool = DEFAULT_EXCLUDE_FREQUENCY_RANGE
    filter_window: WindowSpec = DEFAULT_FILTER_WINDOW_TYPE


def change_tone(
    record: np.ndarray,
    tone_value_change: float = DEFAULT_TONE_VALUE_CHANGE,
    tone_mode: ToneMode = DEFAULT_TONE_MODE,
    window_size: int = DEFAULT_TONE_WINDOW_SIZE,
    window: WindowSpec = DEFAULT_TONE_WINDOW_TYPE,
    overlap: float = DEFAULT_TONE_OVERLAP,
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
        multiplier mode and may be negative in semitone mode if its
        conversion produces a representable multiplier.
    tone_mode - ToneMode
        ``ToneMode.MULTIPLIER`` uses ``tone_value_change`` directly;
        ``ToneMode.SEMITONES_NUMBER`` converts it to
        ``2 ** (tone_value_change / SEMITONES_PER_OCTAVE)``.
    window_size - int
        Number of samples in each processing window.
    window - WindowSpec
        SciPy window name or tuple, or a NumPy array of length ``window_size``;
        ``"rect"`` aliases SciPy's ``"boxcar"`` window.
    overlap - float
        Fraction of overlap between 0 inclusive and 1 exclusive.

    Returns
    -------
    np.ndarray: Floating-point audio with the input's sample count and channel
        layout.

    Notes
    -----
    By default, ``tone_value_change`` is 0 and ``tone_mode`` is
    ``ToneMode.SEMITONES_NUMBER``, so the pitch is unchanged.
    When the effective multiplier is above 1, it cannot exceed the recording's
    sample count divided by ``window_size``.
    In multiplier mode, values above 1 raise pitch and values below 1 lower
    it; for example, 2.0 is one octave up. A semitone number of 12 is one
    octave up, -12 is one octave down, and 0 leaves pitch unchanged.
    For each grain, it computes cyclic autocorrelation over a context twice
    the desired window size. It chooses a peak near the desired window size
    and uses that peak lag as the grain length. The search range is set by
    ``AUTOCORRELATION_PEAK_RANGE_FRACTION`` in ``constants.py``. Each windowed
    grain is then Fourier-resampled, phase-aligned to the previous output grain
    over their overlap, and overlap-added. Fourier resampling assumes each
    grain is periodic, which can affect grain edges. Defaults are a 2048-sample
    Hann window and 75% overlap.
    """
    _validate_record(record)
    multiplier = _convert_tone_value_to_multiplier(tone_value_change, tone_mode)
    _validate_window_settings(window_size, overlap)
    if multiplier > 1:
        _validate_compression_limit(multiplier, len(record), window_size)

    float_record = _convert_record_to_float(record)
    was_mono = float_record.ndim == 1
    channels = float_record[:, np.newaxis] if was_mono else float_record

    _make_window(window, window_size, channels.dtype)

    shifted = _overlap_add_grains(
        channels,
        window,
        window_size,
        multiplier,
        overlap,
        _describe_window(window),
    )
    return shifted[:, 0] if was_mono else shifted


def change_speed(
    record: np.ndarray,
    speed_multiplier: float = DEFAULT_SPEED_MULTIPLIER,
    window_size: int = DEFAULT_SPEED_WINDOW_SIZE,
    window: WindowSpec = DEFAULT_SPEED_WINDOW_TYPE,
    overlap: float = DEFAULT_SPEED_OVERLAP,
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
        ``"rect"`` aliases SciPy's ``"boxcar"`` window, and
        ``"padded_triangle"`` selects a triangular window with zero padding at
        both ends.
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
    The algorithm copies grains without resampling them. For each grain, it
    computes cyclic autocorrelation over a context twice the desired window
    size and uses a peak near that size as the grain length. It advances through
    the input by ``speed_multiplier`` times the output hop, then overlap-adds
    each grain. This keeps pitch within each grain approximately unchanged,
    though overlaps can produce audible artifacts. Each grain receives a
    unit-magnitude phase rotation chosen from its complex cross-correlation
    with the previous grain. The autocorrelation search range is set by
    ``AUTOCORRELATION_PEAK_RANGE_FRACTION`` in ``constants.py``.
    When ``speed_multiplier`` is above 1, it cannot exceed the recording's
    sample count divided by ``window_size``. The shared default window is Hann.
    Other named windows require SciPy.
    """
    _validate_record(record)
    speed = _validate_speed_multiplier(speed_multiplier)
    _validate_window_settings(window_size, overlap)
    if speed > 1:
        _validate_compression_limit(speed, len(record), window_size)

    float_record = _convert_record_to_float(record)
    was_mono = float_record.ndim == 1
    channels = float_record[:, np.newaxis] if was_mono else float_record
    _make_window(window, window_size, channels.dtype)

    output_length = max(1, round(len(channels) / speed))
    shifted = _overlap_add_time_scaled_grains(
        channels,
        output_length,
        window,
        window_size,
        _describe_window(window),
        overlap,
        speed,
    )
    return shifted[:, 0] if was_mono else shifted


def change_amplitude(
    record: np.ndarray,
    rules: Sequence[AmplitudeRule] | None = None,
    filter_order: int = DEFAULT_FIR_FILTER_ORDER,
    sample_rate: float | None = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """
    Apply ordered amplitude transformations to audio.

    Returns mono input as a 1D array and multichannel input as a 2D array with
    the same channel layout. The result uses floating-point samples.

    Parameters
    ----------
    record - np.ndarray
        Mono audio shaped (samples,) or multichannel audio shaped
        (samples, channels).
    rules - Sequence[AmplitudeRule] | None
        Ordered transformation rules; None applies one default logarithmic
        transformation to the whole recording, while an empty sequence leaves
        the audio unchanged.
    filter_order - int
        Odd number of FIR filter coefficients used by frequency rules.
    sample_rate - float | None
        Sample rate in Hz, required for frequency rules and time ranges in
        seconds.

    Returns
    -------
    np.ndarray
        Floating-point audio with the input shape and channel layout.

    Notes
    -----
    Each rule combines its conditions with logical AND. Rules run in list order,
    and each rule sees the audio produced by the earlier rules. A rule with no
    conditions applies to the whole recording. Amplitude bounds can be absolute
    values or percentages of the original recording peak. Time ranges are
    half-open: the start is included and the end is excluded. Frequency rules
    use FIR filters designed with their selected window. The default rule is a
    logarithmic curve with amount 1. It maps signed sample x to
    sign(x) * log1p(abs(x)) / log(2). Custom functions receive the signed audio
    array, not its absolute values, and must return a same-shaped finite real
    array. Integer PCM input is normalized to floating point; float input keeps
    its scale. Output is not clipped.
    """
    _validate_record(record)
    float_record = _convert_record_to_float(record)
    was_mono = float_record.ndim == 1
    channels = float_record[:, np.newaxis] if was_mono else float_record

    if rules is None:
        rules = (AmplitudeRule(),)
    _validate_amplitude_rules(rules, len(channels), sample_rate, filter_order)

    result = channels.copy()
    recording_peak = float(np.max(np.abs(channels)))
    for rule in rules:
        result = _apply_amplitude_rule(
            result,
            rule,
            recording_peak,
            sample_rate,
            filter_order,
        )

    return result[:, 0] if was_mono else result


def _validate_amplitude_rules(
    rules: Sequence[AmplitudeRule],
    sample_count: int,
    sample_rate: float | None,
    filter_order: int,
) -> None:
    """Validate rules and the sample-rate-dependent conditions they use.

    Parameters
    ----------
    rules - Sequence[AmplitudeRule]
        Ordered transformations to validate.
    sample_count - int
        Number of samples in the recording.
    sample_rate - float | None
        Sample rate required for frequency or seconds-based conditions.
    filter_order - int
        Odd FIR coefficient count used for frequency conditions.

    Returns
    -------
    None
        No value is returned; invalid rules raise an exception.
    """
    if not isinstance(rules, Sequence) or isinstance(rules, (str, bytes)):
        raise TypeError("rules must be a sequence of AmplitudeRule values")
    if any(not isinstance(rule, AmplitudeRule) for rule in rules):
        raise TypeError("each rule must be an AmplitudeRule")

    if sample_rate is not None and (
            not _is_finite_real(sample_rate) or sample_rate <= 0
    ):
        raise ValueError("sample_rate must be finite and greater than 0")

    has_frequency_rule = False
    needs_sample_rate = False
    for rule in rules:
        _validate_amplitude_mode(rule.mode)
        _validate_amplitude_function(
            rule.custom_function,
            "AmplitudeRule.custom_function",
        )
        if rule.custom_function is None:
            _validate_amplitude_amount(rule.amount, rule.mode, "AmplitudeRule.amount")
        if not isinstance(rule.exclude_frequency_range, (bool, np.bool_)):
            raise TypeError("exclude_frequency_range must be a bool")

        if rule.amplitude_range is not None:
            amplitude_range = rule.amplitude_range
            if not isinstance(amplitude_range, AmplitudeRange):
                raise TypeError("amplitude_range must be an AmplitudeRange or None")
            if not _is_finite_real(amplitude_range.minimum) or not _is_finite_real(
                    amplitude_range.maximum,
            ):
                raise ValueError("amplitude range boundaries must be finite numbers")
            if amplitude_range.maximum <= amplitude_range.minimum:
                raise ValueError("amplitude range maximum must exceed its minimum")
            if not isinstance(amplitude_range.unit, AmplitudeRangeUnit):
                raise TypeError("amplitude range unit must be an AmplitudeRangeUnit")
            if amplitude_range.unit is AmplitudeRangeUnit.ABSOLUTE:
                if amplitude_range.minimum < 0:
                    raise ValueError(
                        "absolute amplitude range minimum must be nonnegative",
                    )
            elif (
                    amplitude_range.minimum < 0
                    or amplitude_range.maximum > PERCENTAGE_SCALE
            ):
                raise ValueError(
                    "percentage amplitude bounds must be between 0 and 100",
                )

        if rule.frequency_range is not None:
            frequency_range = rule.frequency_range
            if not isinstance(frequency_range, FrequencyRange):
                raise TypeError("frequency_range must be a FrequencyRange or None")
            if (
                    not _is_finite_real(frequency_range.low_hz)
                    or not _is_finite_real(frequency_range.high_hz)
            ):
                raise ValueError("frequency bounds must be finite numbers")
            if (
                    frequency_range.low_hz < 0
                    or frequency_range.high_hz <= frequency_range.low_hz
            ):
                raise ValueError("frequency range must satisfy 0 <= low_hz < high_hz")
            has_frequency_rule = True
            needs_sample_rate = True
        elif rule.exclude_frequency_range:
            raise ValueError(
                "exclude_frequency_range requires a frequency_range",
            )

        if rule.time_range is not None:
            time_range = rule.time_range
            if not isinstance(time_range, TimeRange):
                raise TypeError("time_range must be a TimeRange or None")
            if not isinstance(time_range.unit, TimeUnit):
                raise TypeError("time range unit must be a TimeUnit")
            if not _is_finite_real(time_range.start) or not _is_finite_real(
                    time_range.end,
            ):
                raise ValueError("time range boundaries must be finite numbers")
            if time_range.start < 0 or time_range.end <= time_range.start:
                raise ValueError(
                    "time range must start at or after 0 and have positive length",
                )
            if time_range.unit is TimeUnit.SAMPLES:
                if not float(time_range.start).is_integer() or not float(
                        time_range.end,
                ).is_integer():
                    raise ValueError(
                        "sample-based time range boundaries must be integers",
                    )
                if time_range.end > sample_count:
                    raise ValueError(
                        "sample-based time range must be within the recording",
                    )
            else:
                needs_sample_rate = True
                if sample_rate is not None:
                    if time_range.end > sample_count / sample_rate:
                        raise ValueError(
                            "seconds-based time range must be within the recording",
                        )
                    if round(time_range.start * sample_rate) >= round(
                            time_range.end * sample_rate,
                    ):
                        raise ValueError(
                            "seconds-based time range must include at least one sample",
                        )

    if needs_sample_rate and sample_rate is None:
        raise ValueError(
            "sample_rate is required for frequency rules and time ranges in seconds",
        )
    if has_frequency_rule:
        if isinstance(filter_order, (bool, np.bool_)) or not isinstance(
                filter_order, (int, np.integer),
        ):
            raise TypeError("filter_order must be an odd integer")
        if (
                filter_order < MINIMUM_FIR_FILTER_ORDER
                or filter_order % 2 == 0
        ):
            raise ValueError(
                "filter_order must be an odd integer of at least "
                f"{MINIMUM_FIR_FILTER_ORDER}",
            )
        nyquist = float(sample_rate) / NYQUIST_FREQUENCY_DIVISOR
        for rule in rules:
            if rule.frequency_range is None:
                continue
            low_hz, high_hz = (
                rule.frequency_range.low_hz,
                rule.frequency_range.high_hz,
            )
            if high_hz > nyquist:
                raise ValueError(
                    "frequency range must not exceed the Nyquist frequency",
                )
            if low_hz == 0 and high_hz == nyquist:
                continue
            if not isinstance(rule.filter_window, (str, tuple, np.ndarray)):
                raise TypeError(
                    "filter_window must be a SciPy window name, tuple, or array",
                )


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


def _is_finite_real(value: object) -> bool:
    """Check whether a value is a finite, non-boolean real number.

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


def _apply_amplitude_rule(
    samples: np.ndarray,
    rule: AmplitudeRule,
    recording_peak: float,
    sample_rate: float | None,
    filter_order: int,
) -> np.ndarray:
    """Apply one rule to the current audio and return the updated audio.

    Parameters
    ----------
    samples - np.ndarray
        Current floating-point audio shaped (samples, channels).
    rule - AmplitudeRule
        Transformation and optional conditions to apply.
    recording_peak - float
        Maximum absolute input amplitude before any rules are applied.
    sample_rate - float | None
        Sample rate needed for frequency and seconds-based conditions.
    filter_order - int
        Number of FIR coefficients used to isolate a frequency range.

    Returns
    -------
    np.ndarray
        Audio after applying this rule.
    """
    mask = np.ones(samples.shape, dtype=bool)
    magnitudes = np.abs(samples)

    if rule.amplitude_range is not None:
        amplitude_range = rule.amplitude_range
        if amplitude_range.unit is AmplitudeRangeUnit.PERCENT_OF_RECORDING_PEAK:
            percentages = (
                np.zeros_like(magnitudes)
                if recording_peak == 0
                else magnitudes * (PERCENTAGE_SCALE / recording_peak)
            )
            mask &= (percentages >= amplitude_range.minimum) & (
                    percentages < amplitude_range.maximum
            )
        else:
            lower = amplitude_range.minimum
            upper = amplitude_range.maximum
            mask &= (magnitudes >= lower) & (magnitudes < upper)

    if rule.time_range is not None:
        time_range = rule.time_range
        if time_range.unit is TimeUnit.SECONDS:
            start = round(time_range.start * float(sample_rate))
            end = round(time_range.end * float(sample_rate))
        else:
            start, end = int(time_range.start), int(time_range.end)
        time_mask = np.zeros(len(samples), dtype=bool)
        time_mask[start:end] = True
        mask &= time_mask[:, np.newaxis]

    if rule.frequency_range is None:
        transformed = _transform_rule(samples, rule)
        result = samples.copy()
        result[mask] = transformed[mask]
        return result

    if (
            rule.exclude_frequency_range
            and rule.frequency_range.low_hz == 0
            and rule.frequency_range.high_hz
            == float(sample_rate) / NYQUIST_FREQUENCY_DIVISOR
    ):
        return samples.copy()

    band = _filter_frequency_range(
        samples,
        rule.frequency_range,
        rule.exclude_frequency_range,
        float(sample_rate),
        filter_order,
        rule.filter_window,
    )
    transformed_band = _transform_rule(band, rule)
    result = samples.copy()
    result[mask] += (transformed_band - band)[mask]
    return result


def _transform_rule(samples: np.ndarray, rule: AmplitudeRule) -> np.ndarray:
    """Apply one built-in or custom amplitude mapping to an array.

    Parameters
    ----------
    samples - np.ndarray
        Signed audio array to transform.
    rule - AmplitudeRule
        Selects a built-in mapping or custom function.

    Returns
    -------
    np.ndarray
        Transformed samples with the same shape.
    """
    if rule.custom_function is not None:
        transformed = np.asarray(rule.custom_function(samples.copy()))
        if transformed.shape != samples.shape:
            raise ValueError(
                "custom_function must return an array with the input shape",
            )
        if transformed.dtype.kind not in "iuf" or not np.all(np.isfinite(transformed)):
            raise ValueError("custom_function must return finite real sample values")
        return transformed.astype(samples.dtype, copy=False)

    if rule.mode is AmplitudeMode.LINEAR:
        return samples * float(rule.amount)
    magnitude = np.abs(samples)
    transformed_magnitude = np.log1p(float(rule.amount) * magnitude) / np.log1p(
        float(rule.amount),
    )
    return np.copysign(transformed_magnitude, samples)


def _filter_frequency_range(
    samples: np.ndarray,
    frequency_range: FrequencyRange,
    exclude_frequency_range: bool,
    sample_rate: float,
    filter_order: int,
    window: WindowSpec,
) -> np.ndarray:
    """Extract a frequency band or its complement using an FIR filter.

    Parameters
    ----------
    samples - np.ndarray
        Audio shaped (samples, channels).
    frequency_range - FrequencyRange
        Lower and upper frequency bounds in Hz.
    exclude_frequency_range - bool
        Whether to extract frequencies outside the selected range.
    sample_rate - float
        Audio sample rate in Hz.
    filter_order - int
        Odd number of FIR coefficients.
    window - WindowSpec
        SciPy window used to design the FIR filter.

    Returns
    -------
    np.ndarray
        Filtered audio shaped like the input.
    """
    try:
        from scipy.signal import fftconvolve, firwin
    except ImportError as exc:
        raise ImportError("Frequency rules require the 'scipy' package") from exc

    nyquist = sample_rate / NYQUIST_FREQUENCY_DIVISOR
    low_hz, high_hz = frequency_range.low_hz, frequency_range.high_hz
    if low_hz == 0 and high_hz == nyquist:
        return np.zeros_like(samples) if exclude_frequency_range else samples.copy()

    components = []
    if exclude_frequency_range:
        if low_hz > 0:
            components.append((low_hz, True))
        if high_hz < nyquist:
            components.append((high_hz, False))
    elif low_hz == 0:
        components.append((high_hz, True))
    elif high_hz == nyquist:
        components.append((low_hz, False))
    else:
        coefficients = _design_fir(
            filter_order,
            [low_hz, high_hz],
            "bandpass",
            window,
            sample_rate,
            firwin,
        )
        return _convolve_channels(samples, coefficients, fftconvolve)

    filtered = np.zeros_like(samples)
    for cutoff, pass_zero in components:
        coefficients = _design_fir(
            filter_order,
            cutoff,
            pass_zero,
            window,
            sample_rate,
            firwin,
        )
        filtered += _convolve_channels(samples, coefficients, fftconvolve)
    return filtered


def _design_fir(
    filter_order: int,
    cutoff: float | list[float],
    pass_zero: bool | str,
    window: WindowSpec,
    sample_rate: float,
    firwin: Callable,
) -> np.ndarray:
    """Design FIR coefficients for one frequency region.

    Parameters
    ----------
    filter_order - int
        Number of FIR coefficients.
    cutoff - float | list[float]
        Filter cutoff frequency or pair of band edges.
    pass_zero - bool | str
        FIR pass-band configuration.
    window - WindowSpec
        Window used to design the filter.
    sample_rate - float
        Audio sample rate in Hz.
    firwin - Callable
        SciPy FIR design function.

    Returns
    -------
    np.ndarray
        FIR filter coefficients.
    """
    try:
        return firwin(
            filter_order,
            cutoff,
            window=window,
            pass_zero=pass_zero,
            fs=sample_rate,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid frequency range or filter window") from exc


def _convolve_channels(
    samples: np.ndarray,
    coefficients: np.ndarray,
    fftconvolve: Callable,
) -> np.ndarray:
    """Convolve each audio channel with the same FIR filter.

    Parameters
    ----------
    samples - np.ndarray
        Audio shaped (samples, channels).
    coefficients - np.ndarray
        FIR filter coefficients.
    fftconvolve - Callable
        SciPy convolution function.

    Returns
    -------
    np.ndarray
        Filtered audio shaped like the input.
    """
    return np.column_stack(
        [
            fftconvolve(samples[:, channel], coefficients, mode="same")
            for channel in range(samples.shape[1])
        ],
    )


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
    output_length: int,
    window_spec: WindowSpec,
    desired_window_size: int,
    window_description: str,
    overlap: float,
    speed_multiplier: float,
) -> np.ndarray:
    """
    Build a time-scaled signal from autocorrelation-sized, unresampled grains.

    Parameters
    ----------
    record - np.ndarray
        Floating-point audio shaped ``(samples, channels)``.
    output_length - int
        Number of samples in the output.
    window_spec - WindowSpec
        Window name, tuple, or NumPy window array.
    desired_window_size - int
        Requested window size used to select autocorrelation peaks.
    window_description - str
        Readable description of the selected window.
    overlap - float
        Requested fraction of overlap between consecutive output grains.
    speed_multiplier - float
        Ratio between input and output movement.

    Returns
    -------
    np.ndarray
        Time-scaled audio shaped ``(output_length, channels)``.
    """
    channel_count = record.shape[1]
    maximum_window_size = _maximum_autocorrelation_window_size(
        desired_window_size,
    )
    padding = desired_window_size + 2 * maximum_window_size
    output = np.zeros(
        (output_length + 2 * padding, channel_count), dtype=record.dtype,
    )
    weight_sum = np.zeros(output_length + 2 * padding, dtype=record.dtype)
    timeline_start = padding
    desired_frame_start = -(desired_window_size // 2)
    input_position = float(desired_frame_start)
    output_start = desired_frame_start
    last_window_size = desired_window_size
    last_hop_size = max(1, int(desired_window_size * (1.0 - overlap)))
    previous_grain = None
    previous_output_start = None

    while output_start < output_length:
        input_start = round(input_position)
        actual_window_size = _find_autocorrelation_window_size(
            record,
            input_start,
            desired_window_size,
        )
        analysis_window = _make_adaptive_window(
            window_spec,
            desired_window_size,
            actual_window_size,
            record.dtype,
        )
        frame = _extract_padded_frame(record, input_start, actual_window_size)
        output_slice_start = timeline_start + output_start
        output_slice = slice(
            output_slice_start,
            output_slice_start + actual_window_size,
        )
        padded_frame = frame * analysis_window[:, np.newaxis]
        if previous_grain is not None:
            padded_frame = _phase_align_grain(
                previous_grain,
                padded_frame,
                previous_output_start,
                output_start,
            )
        output[output_slice] += padded_frame
        weight_sum[output_slice] += analysis_window ** 2
        previous_grain = padded_frame
        previous_output_start = output_start

        hop_size = max(1, int(actual_window_size * (1.0 - overlap)))
        input_position += speed_multiplier * hop_size
        output_start += hop_size
        last_window_size = actual_window_size
        last_hop_size = hop_size

    output_region = slice(timeline_start, timeline_start + output_length)
    weights = weight_sum[output_region]
    if np.any(weights <= np.finfo(weights.dtype).eps):
        raise ValueError(
            "the chosen settings leave output samples uncovered: "
            f"window={window_description}, desired_window_size="
            f"{desired_window_size}, actual_window_size={last_window_size}, "
            f"overlap={overlap:g}, speed_multiplier={speed_multiplier:g}, "
            f"output_hop/window_size={last_hop_size / last_window_size:g}. "
            "For Hann, use overlap > 0 so output_hop/window_size < 1; "
            "otherwise choose a window with nonzero values where the grains meet",
        )
    return output[output_region] / weights[:, np.newaxis]


def _phase_align_grain(
    previous_grain: np.ndarray,
    current_grain: np.ndarray,
    previous_start: int,
    current_start: int,
) -> np.ndarray:
    """Rotate a grain's phase to best match its predecessor over their overlap.

    Parameters
    ----------
    previous_grain - np.ndarray
        Already windowed previous grain shaped ``(samples, channels)``.
    current_grain - np.ndarray
        Already windowed current grain shaped ``(samples, channels)``.
    previous_start - int
        Previous grain's start in the output timeline.
    current_start - int
        Current grain's start in the output timeline.

    Returns
    -------
    np.ndarray
        Current grain after a unit-magnitude phase rotation.

    Notes
    -----
    The phase correction is the angle of the complex cross-correlation of the
    analytic signals over the overlap. The current analytic signal is
    multiplied by ``exp(1j * correction)``; its magnitude is unchanged.
    """
    overlap_start = max(previous_start, current_start)
    overlap_end = min(
        previous_start + len(previous_grain),
        current_start + len(current_grain),
    )
    if overlap_end <= overlap_start:
        return current_grain

    from scipy.signal import hilbert

    previous_analytic = hilbert(previous_grain, axis=0)
    current_analytic = hilbert(current_grain, axis=0)
    previous_overlap = previous_analytic[
        overlap_start - previous_start:overlap_end - previous_start
    ]
    current_overlap = current_analytic[
        overlap_start - current_start:overlap_end - current_start
    ]
    cross_correlation = np.sum(
        previous_overlap * np.conjugate(current_overlap),
    )
    if not np.isfinite(cross_correlation) or abs(cross_correlation) == 0:
        return current_grain

    phase_correction = np.angle(cross_correlation)
    rotated = np.real(current_analytic * np.exp(1j * phase_correction))
    return rotated.astype(current_grain.dtype, copy=False)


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
        Finite multiplier or semitone number.
    tone_mode - ToneMode
        Selects multiplier or semitone-number interpretation.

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
            multiplier = math.pow(
                OCTAVE_FREQUENCY_RATIO,
                value / SEMITONES_PER_OCTAVE,
            )
        except OverflowError as exc:
            raise ValueError("semitone number is too large to represent") from exc
        if multiplier == 0:
            raise ValueError("semitone number is too small to represent")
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
    if window_size < MINIMUM_WINDOW_SIZE:
        raise ValueError(
            f"window_size must be at least {MINIMUM_WINDOW_SIZE} samples",
        )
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
        midpoint = float(limits.max + 1) / UNSIGNED_PCM_MIDPOINT_DIVISOR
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
        SciPy window name or tuple, a one-dimensional NumPy window array, or
        the project-specific ``"padded_triangle"`` window.
    window_size - int
        Required number of window samples.
    dtype - np.dtype
        Numeric dtype used for the returned window values.

    Returns
    -------
    np.ndarray
        Finite, nonzero window values shaped ``(window_size,)``.
    """
    if isinstance(window, str) and window == PADDED_TRIANGLE_WINDOW_NAME:
        padding = max(
            1,
            round(window_size * TRIANGLE_WINDOW_PADDING_FRACTION),
        )
        active_length = window_size - 2 * padding
        if active_length < 1:
            raise ValueError(
                "padded_triangle requires a window_size of at least 3 samples",
            )
        triangle_positions = np.linspace(-1.0, 1.0, active_length + 2)[1:-1]
        values = np.zeros(window_size, dtype=dtype)
        values[padding:padding + active_length] = 1.0 - np.abs(triangle_positions)
    elif isinstance(window, np.ndarray):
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


def _describe_window(window: WindowSpec) -> str:
    """Describe a selected window without printing an entire window array.

    Parameters
    ----------
    window - WindowSpec
        Selected window name, tuple, or NumPy array.

    Returns
    -------
    str
        Readable window name or array length.
    """
    if isinstance(window, np.ndarray):
        return f"NumPy array (length {len(window)})"
    return repr(window)


def _maximum_autocorrelation_window_size(desired_window_size: int) -> int:
    """Calculate the largest lag allowed by the autocorrelation search range.

    Parameters
    ----------
    desired_window_size - int
        Requested base window size in samples.

    Returns
    -------
    int
        Maximum selected window length in samples.
    """
    return min(
        2 * desired_window_size - 1,
        round(
            desired_window_size
            * (1.0 + AUTOCORRELATION_PEAK_RANGE_FRACTION),
        ),
    )


def _find_autocorrelation_window_size(
    record: np.ndarray,
    context_start: int,
    desired_window_size: int,
) -> int:
    """Choose a grain length from a cyclic autocorrelation peak near the target.

    Parameters
    ----------
    record - np.ndarray
        Audio shaped ``(samples, channels)``.
    context_start - int
        Start of the local context in the source recording.
    desired_window_size - int
        Desired window size and expected autocorrelation lag, in samples.

    Returns
    -------
    int
        Peak lag selected as the grain length, in samples.

    Notes
    -----
    The context is twice the desired window size. Correlation values are not
    normalized. The range around the desired lag is set by
    ``AUTOCORRELATION_PEAK_RANGE_FRACTION``.
    """
    from scipy.fft import irfft, rfft

    context_length = 2 * desired_window_size
    context = _extract_padded_frame(record, context_start, context_length)
    context -= np.mean(context, axis=0, keepdims=True)
    spectrum = rfft(context, axis=0)
    power = np.sum(np.abs(spectrum) ** 2, axis=1)
    cyclic_autocorrelation = irfft(power, n=context_length)

    peak_range = AUTOCORRELATION_PEAK_RANGE_FRACTION
    minimum_lag = max(1, round(desired_window_size * (1.0 - peak_range)))
    maximum_lag = min(
        context_length - 1,
        round(desired_window_size * (1.0 + peak_range)),
    )
    if maximum_lag < minimum_lag:
        return desired_window_size

    candidate_lags = cyclic_autocorrelation[minimum_lag:maximum_lag + 1]
    return minimum_lag + int(np.argmax(candidate_lags))


def _make_adaptive_window(
    window_spec: WindowSpec,
    desired_window_size: int,
    actual_window_size: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Create a selected window with an autocorrelation-chosen length.

    Parameters
    ----------
    window_spec - WindowSpec
        Selected SciPy window or user-supplied NumPy window.
    desired_window_size - int
        Length of a user-supplied window array.
    actual_window_size - int
        Length selected from the autocorrelation peak.
    dtype - np.dtype
        Desired output dtype.

    Returns
    -------
    np.ndarray
        Window values shaped ``(actual_window_size,)``.
    """
    if isinstance(window_spec, np.ndarray):
        old_positions = np.linspace(0.0, 1.0, desired_window_size)
        new_positions = np.linspace(0.0, 1.0, actual_window_size)
        return np.interp(new_positions, old_positions, window_spec).astype(
            dtype,
            copy=False,
        )
    return _make_window(window_spec, actual_window_size, dtype)


def _overlap_add_grains(
    record: np.ndarray,
    window_spec: WindowSpec,
    desired_window_size: int,
    tone_multiplier: float,
    overlap: float,
    window_description: str,
) -> np.ndarray:
    """
    Autocorrelation-size, resample, center, and overlap-add audio grains.

    Parameters
    ----------
    record - np.ndarray
        Floating-point audio shaped ``(samples, channels)``.
    window_spec - WindowSpec
        Window name, tuple, or NumPy window array.
    desired_window_size - int
        Requested window size used as the target autocorrelation lag.
    tone_multiplier - float
        Factor used to resample each grain and change pitch.
    overlap - float
        Requested fraction of overlap between consecutive grains.
    window_description - str
        Readable description of the selected window.

    Returns
    -------
    np.ndarray
        Pitch-shifted audio shaped like ``record``.
    """
    sample_count, channel_count = record.shape
    maximum_window_size = _maximum_autocorrelation_window_size(
        desired_window_size,
    )
    maximum_grain_length = max(
        1,
        round(maximum_window_size / tone_multiplier),
    )
    maximum_hop_size = _calculate_hop_size(
        maximum_window_size,
        maximum_grain_length,
        overlap,
    )
    padding = (
        desired_window_size
        + maximum_window_size
        + maximum_grain_length
        + maximum_hop_size
    )

    output = np.zeros(
        (sample_count + 2 * padding, channel_count), dtype=record.dtype,
    )
    weight_sum = np.zeros(sample_count + 2 * padding, dtype=record.dtype)

    frame_start = -(desired_window_size // 2)
    stop_start = sample_count + desired_window_size // 2 + 1
    last_window_size = desired_window_size
    last_grain_length = max(1, round(desired_window_size / tone_multiplier))
    last_hop_size = _calculate_hop_size(
        desired_window_size,
        last_grain_length,
        overlap,
    )
    previous_grain = None
    previous_output_start = None

    while frame_start < stop_start:
        actual_window_size = _find_autocorrelation_window_size(
            record,
            frame_start,
            desired_window_size,
        )
        grain_length = max(1, round(actual_window_size / tone_multiplier))
        analysis_window = _make_adaptive_window(
            window_spec,
            desired_window_size,
            actual_window_size,
            record.dtype,
        )
        synthesis_window = _fft_resample(analysis_window, grain_length)
        frame = _extract_padded_frame(record, frame_start, actual_window_size)
        windowed_frame = frame * analysis_window[:, np.newaxis]
        shifted_frame = _fft_resample(windowed_frame, grain_length)

        # Resampling shortens grains for tone up and lengthens them for tone down.
        contribution = shifted_frame * synthesis_window[:, np.newaxis]
        frame_weights = synthesis_window ** 2

        # Keep each grain centered at its original position on the timeline.
        output_start = frame_start + (actual_window_size - grain_length) // 2
        if previous_grain is not None:
            contribution = _phase_align_grain(
                previous_grain,
                contribution,
                previous_output_start,
                output_start,
            )
        output_slice_start = padding + output_start
        output_slice = slice(output_slice_start, output_slice_start + grain_length)

        output[output_slice] += contribution
        weight_sum[output_slice] += frame_weights
        previous_grain = contribution
        previous_output_start = output_start
        hop_size = _calculate_hop_size(
            actual_window_size,
            grain_length,
            overlap,
        )
        frame_start += hop_size
        last_window_size = actual_window_size
        last_grain_length = grain_length
        last_hop_size = hop_size

    original_region = slice(padding, padding + sample_count)
    original_weights = weight_sum[original_region]
    if np.any(original_weights <= 0):
        raise ValueError(
            "the chosen settings leave output samples uncovered: "
            f"window={window_description}, desired_window_size="
            f"{desired_window_size}, actual_window_size={last_window_size}, "
            f"overlap={overlap:g}, tone_multiplier={tone_multiplier:g}, "
            f"grain_length/actual_window_size="
            f"{last_grain_length / last_window_size:g}, "
            f"grain_hop/grain_length={last_hop_size / last_grain_length:g}. "
            "For Hann, use overlap > 0 so grain_hop/grain_length < 1; "
            "otherwise choose a window with nonzero values where the grains meet",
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
