"""Read and write audio recordings as NumPy arrays.

Common recording formats include WAV, MP3, FLAC, AAC/M4A, Ogg Vorbis,
Opus, AIFF, and WMA. WAV, FLAC, OGG/OGA, AIFF, and AU are handled through
``soundfile`` (libsndfile); other listed formats use the optional ``pydub``
package and an FFmpeg installation. Files read from disk are returned as
float32 samples, normally in the range [-1.0, 1.0]; array and list inputs
retain their inferred dtype. Integer arrays passed to ``write`` are
interpreted as full-range PCM and normalized before encoding. Multichannel
audio has shape (frames, channels); mono audio has shape (frames,).

Install ``numpy`` and ``soundfile`` for the core formats. For MP3, AAC/M4A,
Opus, and WMA, also install ``pydub`` and FFmpeg. Written files use a fixed
44.1 kHz sample rate.
"""

from __future__ import annotations

from typing import BinaryIO
from pathlib import Path
from typing import TypeAlias

import numpy as np
from constants import *

AudioInput: TypeAlias = np.ndarray | list | str | Path | BinaryIO

def read(
    record: AudioInput,
    change_to_1d_array: bool = DEFAULT_CHANGE_TO_1D_ARRAY,
) -> np.ndarray:
    """Return an audio recording as a NumPy array.

    ``record`` may be an existing array, a rectangular list of samples, a
    path to a supported audio file, or an open binary audio file. For an open
    file, its ``name`` must have a supported extension so the decoder can be
    selected. When ``change_to_1d_array=False``, array inputs are returned
    unchanged. File reads return float32 samples. By default, multichannel audio is converted to
    mono by taking the arithmetic mean across channels. Set
    ``change_to_1d_array=False`` to preserve the original channel layout.
    """
    _validate_channel_option(change_to_1d_array)
    if isinstance(record, np.ndarray):
        _validate_samples(record, "record")
        return _maybe_combine_channels(record, change_to_1d_array)

    if isinstance(record, list):
        try:
            samples = np.asarray(record)
        except (TypeError, ValueError) as exc:
            raise ValueError("record must be a rectangular list of numeric samples") from exc
        _validate_samples(samples, "record")
        return _maybe_combine_channels(samples, change_to_1d_array)

    is_file_object = hasattr(record, "read")
    if is_file_object:
        if not hasattr(record, "seek") or not hasattr(record, "name"):
            raise TypeError("record file objects must be seekable and have a name with a supported audio extension")
        if getattr(record, "closed", False):
            raise ValueError("record file object is closed")
        filename = getattr(record, "name", None)
        extension = Path(filename).suffix.lower().lstrip(".") if isinstance(filename, (str, Path)) else ""
        if extension not in AUDIO_FORMATS:
            raise ValueError(f"File object's name must have a supported audio extension; supported: {', '.join(sorted(AUDIO_FORMATS))}")
        try:
            record.seek(0)
        except (OSError, ValueError) as exc:
            raise ValueError("record file object must be seekable") from exc
        if not isinstance(record.read(0), bytes):
            raise TypeError("record must be an open binary file, not a text file")
        record.seek(0)
        samples = _read_file_object(record, extension)
        return _maybe_combine_channels(samples, change_to_1d_array)

    if not isinstance(record, (str, Path)):
        raise TypeError("record must be a NumPy array, list, str path, pathlib.Path, or open binary audio file")
    if isinstance(record, str) and not record.strip():
        raise ValueError("record path must not be empty")

    path = Path(record).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Audio path is not a file: {path}")

    extension = path.suffix.lower().lstrip(".")
    if extension not in AUDIO_FORMATS:
        raise ValueError(f"Unsupported audio file extension {path.suffix!r}. Supported: {', '.join(sorted(AUDIO_FORMATS))}")

    if extension in SOUNDFILE_FORMATS:
        try:
            import soundfile as sf

            samples, _sample_rate = sf.read(
                path,
                dtype=DEFAULT_AUDIO_READ_DTYPE,
                always_2d=False,
            )
            return _maybe_combine_channels(samples, change_to_1d_array)
        except ImportError as exc:
            raise ImportError("Reading this format requires the 'soundfile' package") from exc
        except Exception as exc:
            # libsndfile may not support a particular codec/build; try FFmpeg.
            try:
                samples = _read_with_ffmpeg(path)
                return _maybe_combine_channels(samples, change_to_1d_array)
            except (ImportError, RuntimeError):
                raise ValueError(f"Could not read audio file {path}: {exc}") from exc

    samples = _read_with_ffmpeg(path)
    return _maybe_combine_channels(samples, change_to_1d_array)


def write(
    record: np.ndarray,
    filepath: str | Path,
    type: str | None = DEFAULT_AUDIO_FILE_TYPE,
    change_to_1d_array: bool = DEFAULT_CHANGE_TO_1D_ARRAY,
) -> Path:
    """Write mono or multichannel samples to an audio file and return its path.

    If ``type`` is provided, it selects the output format and the path's
    suffix is changed to match. Otherwise the suffix determines the format.
    Floating point samples should generally be in [-1.0, 1.0]. Integer arrays
    are interpreted as full-range PCM for their dtype (for example, int16
    spans -32768 to 32767). The output sample rate is fixed at 44.1 kHz.
    By default, multichannel input is mixed to mono by taking the arithmetic
    mean across channels. Set ``change_to_1d_array=False`` to retain channels.
    """
    _validate_channel_option(change_to_1d_array)
    if not isinstance(record, np.ndarray):
        raise TypeError("record must be a NumPy array")
    _validate_samples(record, "record")
    if record.ndim not in (1, 2):
        raise ValueError("record must be mono (1D) or multichannel (2D) audio")
    if record.size == 0:
        raise ValueError("record must contain at least one audio sample")
    if record.dtype.kind == "f" and not np.all(np.isfinite(record)):
        raise ValueError("record must contain only finite samples (no NaN or infinity)")
    if not isinstance(filepath, (str, Path)):
        raise TypeError("filepath must be a str or pathlib.Path")
    if isinstance(filepath, str) and not filepath.strip():
        raise ValueError("filepath must not be empty")

    path = Path(filepath).expanduser()
    if type is not None:
        if not isinstance(type, str):
            raise TypeError("type must be a format string or None")
        extension = type.strip().lower().lstrip(".")
        if not extension:
            raise ValueError("type must not be empty; use a format such as 'wav' or 'mp3'")
        if extension not in AUDIO_FORMATS:
            raise ValueError(f"Unsupported audio type {type!r}. Supported: {', '.join(sorted(AUDIO_FORMATS))}")
        path = path.with_suffix(f".{extension}")
    else:
        extension = path.suffix.lower().lstrip(".")
        if not extension:
            raise ValueError("filepath must have an audio extension, or provide type")
        if extension not in AUDIO_FORMATS:
            raise ValueError(f"Unsupported audio file extension {path.suffix!r}. Supported: {', '.join(sorted(AUDIO_FORMATS))}")

    samples = _to_float_samples(record)
    samples = _maybe_combine_channels(samples, change_to_1d_array)
    path.parent.mkdir(parents=True, exist_ok=True)
    if extension in SOUNDFILE_FORMATS:
        try:
            import soundfile as sf

            sf.write(
                path,
                samples,
                DEFAULT_OUTPUT_SAMPLE_RATE,
                format=SOUNDFILE_FORMATS[extension],
            )
        except ImportError as exc:
            raise ImportError("Writing this format requires the 'soundfile' package") from exc
    else:
        _write_with_ffmpeg(samples, path, FFMPEG_FORMATS[extension])
    return path


def _validate_samples(samples: np.ndarray, name: str) -> None:
    if samples.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric samples")
    if samples.ndim not in (1, 2):
        raise ValueError(f"{name} must be a 1D mono or 2D multichannel array")


def _to_float_samples(samples: np.ndarray) -> np.ndarray:
    """Convert normalized floats or full-range integer PCM to float32."""
    if samples.dtype.kind == "i":
        info = np.iinfo(samples.dtype)
        return samples.astype(np.float32) / float(max(abs(info.min), info.max + 1))
    if samples.dtype.kind == "u":
        info = np.iinfo(samples.dtype)
        midpoint = float(info.max + 1) / UNSIGNED_PCM_MIDPOINT_DIVISOR
        return (samples.astype(np.float32) - midpoint) / midpoint
    return samples.astype(np.float32, copy=False)


def _validate_channel_option(change_to_1d_array: bool) -> None:
    if not isinstance(change_to_1d_array, bool):
        raise TypeError("change_to_1d_array must be a bool")


def _maybe_combine_channels(samples: np.ndarray, change_to_1d_array: bool) -> np.ndarray:
    if change_to_1d_array and samples.ndim == 2:
        return samples.mean(axis=1)
    return samples


def _read_with_ffmpeg(path: Path) -> np.ndarray:
    try:
        from pydub import AudioSegment
    except ImportError as exc:
        raise ImportError(
            f"Could not import pydub while reading {path.suffix}: {exc}. "
            "Install pydub; on Python 3.13 or newer, also install 'audioop-lts'."
        ) from exc
    try:
        audio = AudioSegment.from_file(path)
        raw = np.asarray(audio.get_array_of_samples())
        if audio.channels > 1:
            raw = raw.reshape((-1, audio.channels))
        # pydub samples are signed integers; normalize by their full-scale value.
        scale = float(1 << (8 * audio.sample_width - 1))
        return (raw.astype(np.float32) / scale)
    except Exception as exc:
        raise RuntimeError(f"FFmpeg could not decode audio file {path}: {exc}") from exc


def _read_file_object(file_obj: BinaryIO, extension: str) -> np.ndarray:
    if extension in SOUNDFILE_FORMATS:
        try:
            import soundfile as sf

            try:
                samples, _sample_rate = sf.read(
                    file_obj,
                    dtype=DEFAULT_AUDIO_READ_DTYPE,
                    always_2d=False,
                )
                return samples
            except Exception:
                # Some builds may not decode a particular codec; try FFmpeg.
                file_obj.seek(0)
        except ImportError as exc:
            raise ImportError("Reading this format requires the 'soundfile' package") from exc
    return _read_file_object_with_ffmpeg(file_obj, extension)


def _read_file_object_with_ffmpeg(file_obj: BinaryIO, extension: str) -> np.ndarray:
    try:
        from pydub import AudioSegment
    except ImportError as exc:
        raise ImportError(
            f"Could not import pydub while reading {extension}: {exc}. "
            "Install pydub; on Python 3.13 or newer, also install 'audioop-lts'."
        ) from exc
    try:
        file_obj.seek(0)
        audio = AudioSegment.from_file(file_obj, format=FFMPEG_FORMATS.get(extension, extension))
        raw = np.asarray(audio.get_array_of_samples())
        if audio.channels > 1:
            raw = raw.reshape((-1, audio.channels))
        scale = float(1 << (8 * audio.sample_width - 1))
        return raw.astype(np.float32) / scale
    except Exception as exc:
        raise RuntimeError(f"FFmpeg could not decode the open {extension} audio file: {exc}") from exc


def _write_with_ffmpeg(record: np.ndarray, path: Path, output_format: str) -> None:
    try:
        from pydub import AudioSegment
    except ImportError as exc:
        raise ImportError(
            f"Could not import pydub while writing {path.suffix}: {exc}. "
            "Install pydub; on Python 3.13 or newer, also install 'audioop-lts'."
        ) from exc
    samples = np.asarray(record, dtype=np.float32)
    # AudioSegment's raw PCM path expects signed 16-bit samples.
    pcm = np.clip(
        samples,
        NORMALIZED_PCM_MINIMUM,
        NORMALIZED_PCM_MAXIMUM,
    )
    pcm = (pcm * PCM16_MAX_AMPLITUDE).astype(PCM16_NUMPY_DTYPE)
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    audio = AudioSegment(
        data=pcm.tobytes(),
        sample_width=DEFAULT_PCM_SAMPLE_WIDTH_BYTES,
        frame_rate=DEFAULT_OUTPUT_SAMPLE_RATE,
        channels=channels,
    )
    try:
        audio.export(path, format=output_format)
    except Exception as exc:
        raise RuntimeError(f"FFmpeg could not encode {output_format} audio: {exc}") from exc
