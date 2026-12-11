"""Load EEG-headphone and marker streams from a LabRecorder XDF file.

This module is intentionally specific to the silent-only B.R.A.I.N. Lab
protocol. A valid recording contains one 16-channel EEG stream and the
``Sync_Markers`` stream created by ``exg_headphone_silent_only_final.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np


EXPECTED_EEG_CHANNELS = 16
MARKER_STREAM_NAME = "Sync_Markers"
HEADSET_NAME_HINTS: tuple[str, ...] = ("neurable",)


def _info_value(stream: Mapping[str, Any], key: str, default: Any = "") -> Any:
    """Return a scalar value from pyxdf's list-wrapped stream metadata."""
    value = stream.get("info", {}).get(key, default)
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return value


def _stream_description(stream: Mapping[str, Any]) -> str:
    return (
        f"name={_info_value(stream, 'name')!r}, "
        f"type={_info_value(stream, 'type')!r}, "
        f"channels={_info_value(stream, 'channel_count')!r}, "
        f"source_id={_info_value(stream, 'source_id')!r}"
    )


def _channel_count(stream: Mapping[str, Any]) -> int:
    try:
        return int(float(_info_value(stream, "channel_count", 0)))
    except (TypeError, ValueError):
        return 0


def _select_eeg_stream(
    streams: Sequence[Mapping[str, Any]],
    expected_channels: int,
    name_hints: Iterable[str],
) -> Mapping[str, Any]:
    candidates = [
        stream
        for stream in streams
        if str(_info_value(stream, "type")).strip().upper() == "EEG"
        and _channel_count(stream) == expected_channels
    ]

    if not candidates:
        available = "\n  - ".join(_stream_description(s) for s in streams)
        raise ValueError(
            f"No {expected_channels}-channel EEG stream was found in the XDF. "
            f"Available streams:\n  - {available}"
        )

    hints = tuple(str(hint).lower() for hint in name_hints)
    hinted = []
    for stream in candidates:
        identity = (
            f"{_info_value(stream, 'name')} "
            f"{_info_value(stream, 'source_id')}"
        ).lower()
        if any(hint in identity for hint in hints):
            hinted.append(stream)

    if len(hinted) == 1:
        return hinted[0]
    if len(candidates) == 1:
        return candidates[0]

    descriptions = "\n  - ".join(_stream_description(s) for s in candidates)
    raise ValueError(
        "Multiple compatible EEG streams were found, so the headphone stream "
        f"cannot be selected safely:\n  - {descriptions}"
    )


def _select_marker_stream(
    streams: Sequence[Mapping[str, Any]],
    marker_stream_name: str,
) -> Mapping[str, Any]:
    exact = [
        stream
        for stream in streams
        if str(_info_value(stream, "name")).strip() == marker_stream_name
        and str(_info_value(stream, "type")).strip().lower() == "markers"
    ]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        descriptions = "\n  - ".join(_stream_description(s) for s in exact)
        raise ValueError(
            f"More than one {marker_stream_name!r} stream is present:\n"
            f"  - {descriptions}"
        )

    # A single generic marker stream is accepted for legacy recordings, but
    # multiple generic streams are never guessed between.
    generic = [
        stream
        for stream in streams
        if str(_info_value(stream, "type")).strip().lower() == "markers"
    ]
    if len(generic) == 1:
        return generic[0]

    available = "\n  - ".join(_stream_description(s) for s in streams)
    raise ValueError(
        f"The {marker_stream_name!r} marker stream was not found. "
        f"Available streams:\n  - {available}"
    )


def _samples_by_channels(
    stream: Mapping[str, Any], expected_channels: int
) -> np.ndarray:
    series = np.asarray(stream.get("time_series"))
    timestamps = np.asarray(stream.get("time_stamps"), dtype=float).reshape(-1)

    if series.ndim == 1:
        series = series[:, None]
    if series.ndim != 2:
        raise ValueError(f"EEG time_series must be 2-D; received {series.shape}.")

    if series.shape[0] == timestamps.size:
        samples_by_channels = series
    elif series.shape[1] == timestamps.size:
        samples_by_channels = series.T
    else:
        raise ValueError(
            "EEG samples and timestamps do not align: "
            f"time_series={series.shape}, timestamps={timestamps.shape}."
        )

    if samples_by_channels.shape[1] != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} EEG channels but loaded "
            f"{samples_by_channels.shape[1]}."
        )
    return np.asarray(samples_by_channels, dtype=np.float64)


def _extract_channel_names(
    stream: Mapping[str, Any], n_channels: int
) -> List[str]:
    """Extract channel labels without assuming a particular Neurable montage."""
    try:
        channels = stream["info"]["desc"][0]["channels"][0]["channel"]
    except (KeyError, IndexError, TypeError):
        channels = []

    labels: List[str] = []
    for index, channel in enumerate(channels):
        label: Any = None
        if isinstance(channel, Mapping):
            label = channel.get("label") or channel.get("name")
            if isinstance(label, (list, tuple)):
                label = label[0] if label else None
        labels.append(str(label).strip() if label else f"EEG{index + 1:02d}")

    if len(labels) != n_channels:
        labels = [f"EEG{index + 1:02d}" for index in range(n_channels)]
    return labels


def _coerce_marker(value: Any) -> int:
    """Convert XDF marker scalars such as ``[20]``, ``'20'``, or ``20.0``."""
    while isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            raise ValueError("Encountered an empty marker sample.")
        value = value[0]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    number = float(str(value).strip())
    if not np.isfinite(number) or not number.is_integer():
        raise ValueError(f"Marker value {value!r} is not an integer code.")
    return int(number)


def _effective_sampling_rate(timestamps: np.ndarray) -> float:
    differences = np.diff(timestamps)
    differences = differences[np.isfinite(differences) & (differences > 0)]
    if differences.size == 0:
        raise ValueError("EEG timestamps do not contain positive intervals.")
    return float(1.0 / np.median(differences))


def load_data(
    file_path: str | Path,
    *,
    expected_eeg_channels: int = EXPECTED_EEG_CHANNELS,
    marker_stream_name: str = MARKER_STREAM_NAME,
    headset_name_hints: Iterable[str] = HEADSET_NAME_HINTS,
) -> Dict[str, Dict[str, Any]]:
    """Load the EEG headphone and silent-protocol markers from an XDF file.

    Returns EEG data in ``(channels, samples)`` order and markers as a 1-D
    integer array. ``pyxdf`` performs its usual clock synchronization and
    timestamp dejittering while loading the LabRecorder file.
    """
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"XDF file does not exist: {path}")
    if path.suffix.lower() != ".xdf":
        raise ValueError(f"Expected an .xdf file, received: {path.name}")

    try:
        import pyxdf  # Imported lazily so the remaining modules can be tested alone.
    except ImportError as exc:
        raise ImportError(
            "pyxdf is required to read LabRecorder files. Install it with "
            "`pip install pyxdf`."
        ) from exc

    try:
        streams, header = pyxdf.load_xdf(
            str(path),
            synchronize_clocks=True,
            dejitter_timestamps=True,
            verbose=False,
        )
    except Exception as exc:
        raise ValueError(f"Failed to load XDF file {path}: {exc}") from exc

    if not streams:
        raise ValueError(f"The XDF contains no streams: {path}")

    eeg_stream = _select_eeg_stream(
        streams, expected_eeg_channels, headset_name_hints
    )
    marker_stream = _select_marker_stream(streams, marker_stream_name)

    eeg_samples = _samples_by_channels(eeg_stream, expected_eeg_channels)
    eeg_ts = np.asarray(eeg_stream["time_stamps"], dtype=float).reshape(-1)
    eeg_data = eeg_samples.T

    if eeg_ts.size != eeg_data.shape[1]:
        raise ValueError("EEG timestamps do not match the loaded samples.")
    if eeg_ts.size < 2 or np.any(np.diff(eeg_ts) <= 0):
        raise ValueError("EEG timestamps must be strictly increasing.")
    if not np.isfinite(eeg_data).all():
        raise ValueError("EEG stream contains NaN or infinite samples.")

    marker_ts = np.asarray(marker_stream["time_stamps"], dtype=float).reshape(-1)
    raw_markers = np.asarray(marker_stream["time_series"], dtype=object)
    if raw_markers.ndim == 0:
        raw_markers = raw_markers.reshape(1)
    if raw_markers.shape[0] != marker_ts.size and raw_markers.ndim == 2:
        raw_markers = raw_markers.T
    if raw_markers.shape[0] != marker_ts.size:
        raise ValueError(
            "Marker samples and timestamps do not align: "
            f"time_series={raw_markers.shape}, timestamps={marker_ts.shape}."
        )
    markers = np.asarray(
        [_coerce_marker(sample) for sample in raw_markers], dtype=np.int64
    )

    nominal_srate_raw = _info_value(eeg_stream, "nominal_srate", 0.0)
    try:
        nominal_srate = float(nominal_srate_raw)
    except (TypeError, ValueError):
        nominal_srate = 0.0

    effective_srate = _effective_sampling_rate(eeg_ts)
    channel_names = _extract_channel_names(eeg_stream, eeg_data.shape[0])

    return {
        "eeg": {
            "data": eeg_data,
            "ts": eeg_ts,
            "channel_names": channel_names,
            "nominal_srate": nominal_srate,
            "effective_srate": effective_srate,
            "stream_name": str(_info_value(eeg_stream, "name")),
            "stream_type": str(_info_value(eeg_stream, "type")),
            "source_id": str(_info_value(eeg_stream, "source_id")),
        },
        "markers": {
            "data": markers,
            "ts": marker_ts,
            "stream_name": str(_info_value(marker_stream, "name")),
            "stream_type": str(_info_value(marker_stream, "type")),
            "source_id": str(_info_value(marker_stream, "source_id")),
        },
        "xdf": {
            "path": str(path),
            "header": header,
            "stream_count": len(streams),
        },
    }
