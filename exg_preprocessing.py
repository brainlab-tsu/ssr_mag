"""OPM-matched preprocessing for the 16-channel facial ExG headphone."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import signal


DEFAULT_LOW_CUT_HZ = 1.0
DEFAULT_HIGH_CUT_HZ = 50.0
DEFAULT_LINE_FREQUENCY_HZ = 60.0


@dataclass(frozen=True)
class ExgPreprocessingResult:
    """Continuous broadband ExG and its preprocessing record."""

    data: np.ndarray
    timestamps: np.ndarray
    sampling_rate: float
    channel_names: tuple[str, ...]
    report: Dict[str, Any]


# Backward-compatible type name used by earlier notebooks.
PreprocessingResult = ExgPreprocessingResult


def estimate_sampling_rate(timestamps: np.ndarray) -> float:
    """Estimate the effective sampling rate from monotonically increasing LSL time."""
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    intervals = np.diff(timestamps)
    intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
    if intervals.size == 0:
        raise ValueError("Cannot estimate sampling rate from these timestamps.")
    return float(1.0 / np.median(intervals))


def _validate_exg(
    data: np.ndarray,
    timestamps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    signal_data = np.asarray(data, dtype=np.float64)
    time_data = np.asarray(timestamps, dtype=np.float64).reshape(-1)

    if signal_data.ndim != 2:
        raise ValueError("ExG data must have shape (channels, samples).")
    if signal_data.shape[1] != time_data.size:
        raise ValueError(
            f"ExG samples ({signal_data.shape[1]}) and timestamps "
            f"({time_data.size}) differ."
        )
    if signal_data.shape[0] < 2 or signal_data.shape[1] < 10:
        raise ValueError(f"ExG array is too small for filtering: {signal_data.shape}.")
    if not np.isfinite(signal_data).all() or not np.isfinite(time_data).all():
        raise ValueError("ExG data and timestamps must be finite.")
    if np.any(np.diff(time_data) <= 0):
        raise ValueError("ExG timestamps must be strictly increasing.")
    return signal_data, time_data


def _notch_harmonics(
    line_frequency: float,
    high_cut: float,
    nyquist: float,
    sampling_rate: float,
) -> list[float]:
    """Return line harmonics comfortably inside the retained passband."""
    frequencies: list[float] = []
    edge_margin = max(1.0, 0.005 * sampling_rate)
    upper_limit = min(high_cut, nyquist) - edge_margin
    harmonic = float(line_frequency)
    while harmonic < upper_limit:
        frequencies.append(harmonic)
        harmonic += line_frequency
    return frequencies


def _resample_polyphase(
    data: np.ndarray,
    timestamps: np.ndarray,
    source_fs: float,
    target_fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    ratio = Fraction(float(target_fs) / float(source_fs)).limit_denominator(10_000)
    resampled = signal.resample_poly(
        data,
        up=ratio.numerator,
        down=ratio.denominator,
        axis=1,
        padtype="line",
    )
    new_timestamps = timestamps[0] + np.arange(resampled.shape[1]) / target_fs
    return np.asarray(resampled, dtype=np.float64), new_timestamps


def preprocess_exg(
    extracted_data: Dict[str, Dict[str, Any]],
    *,
    low_cut: float = DEFAULT_LOW_CUT_HZ,
    high_cut: float = DEFAULT_HIGH_CUT_HZ,
    line_freq: Optional[float] = DEFAULT_LINE_FREQUENCY_HZ,
    filter_order: int = 5,
    average_reference: bool = False,
    target_fs: Optional[float] = None,
) -> ExgPreprocessingResult:
    """Filter the continuous Neurable stream as facial ExG.

    The hardware labels the 16-channel stream as ``EEG`` in LSL, but sensors
    positioned around the face can contain substantial facial EMG, ocular,
    movement-sensitive, and neural activity. The default 1–50 Hz passband
    matches the primary OPM comparison while retaining the native 500 Hz rate.

    Filtering is performed before epoching. Average reference remains disabled
    by default because it can redistribute localized facial muscle activity.
    """
    if "eeg" not in extracted_data:
        raise KeyError("The loaded session does not contain the LSL 'eeg' stream.")

    stream = extracted_data["eeg"]
    data, timestamps = _validate_exg(stream.get("data"), stream.get("ts"))
    channel_names = tuple(
        str(name)
        for name in stream.get(
            "channel_names", [f"EXG{i + 1:02d}" for i in range(data.shape[0])]
        )
    )
    if len(channel_names) != data.shape[0]:
        channel_names = tuple(f"EXG{i + 1:02d}" for i in range(data.shape[0]))

    native_fs = estimate_sampling_rate(timestamps)
    if not 0 < low_cut < native_fs / 2.0:
        raise ValueError(f"low_cut={low_cut} is invalid for fs={native_fs:.3f} Hz.")
    if high_cut <= low_cut:
        raise ValueError("high_cut must be greater than low_cut.")
    if filter_order < 1:
        raise ValueError("filter_order must be at least 1.")

    output_fs = native_fs if target_fs is None else float(target_fs)
    if output_fs <= 2.0 * low_cut:
        raise ValueError(
            f"target_fs={output_fs} is too low for low_cut={low_cut} Hz."
        )

    native_nyquist = native_fs / 2.0
    output_nyquist = output_fs / 2.0
    safe_upper = min(native_nyquist, output_nyquist) * 0.98
    applied_high_cut = min(float(high_cut), safe_upper)
    if applied_high_cut <= low_cut:
        raise ValueError(
            "No valid passband remains after respecting the sampling-rate Nyquist limit."
        )

    processed = data.copy()
    notch_frequencies: list[float] = []
    if line_freq is not None and line_freq > 0:
        notch_frequencies = _notch_harmonics(
            float(line_freq),
            applied_high_cut,
            native_nyquist,
            native_fs,
        )
        for frequency in notch_frequencies:
            b_notch, a_notch = signal.iirnotch(
                w0=frequency,
                Q=30.0,
                fs=native_fs,
            )
            processed = signal.filtfilt(
                b_notch,
                a_notch,
                processed,
                axis=1,
                padtype="odd",
            )

    bandpass_sos = signal.butter(
        filter_order,
        [float(low_cut), applied_high_cut],
        btype="bandpass",
        fs=native_fs,
        output="sos",
    )
    processed = signal.sosfiltfilt(bandpass_sos, processed, axis=1)

    did_resample = target_fs is not None and not np.isclose(
        output_fs,
        native_fs,
        rtol=1e-4,
        atol=1e-6,
    )
    if did_resample:
        processed, timestamps = _resample_polyphase(
            processed,
            timestamps,
            native_fs,
            output_fs,
        )
    else:
        output_fs = native_fs

    if average_reference:
        processed = processed - processed.mean(axis=0, keepdims=True)

    channel_variances = np.var(processed, axis=1)
    flat_channels = [
        channel_names[index]
        for index, variance in enumerate(channel_variances)
        if not np.isfinite(variance) or variance <= np.finfo(float).eps
    ]
    if flat_channels:
        raise ValueError(
            "Flat or invalid ExG channels were detected after preprocessing: "
            + ", ".join(flat_channels)
        )
    if not np.isfinite(processed).all():
        raise ValueError("Preprocessing produced NaN or infinite values.")

    report: Dict[str, Any] = {
        "signal_interpretation": "broadband facial ExG",
        "lsl_stream_type": stream.get("stream_type", "EEG"),
        "input_shape": tuple(int(value) for value in data.shape),
        "output_shape": tuple(int(value) for value in processed.shape),
        "native_sampling_rate_hz": native_fs,
        "output_sampling_rate_hz": output_fs,
        "requested_low_cut_hz": float(low_cut),
        "requested_high_cut_hz": float(high_cut),
        "applied_low_cut_hz": float(low_cut),
        "applied_high_cut_hz": float(applied_high_cut),
        "notch_frequencies_hz": notch_frequencies,
        "filter_order": int(filter_order),
        "average_reference": bool(average_reference),
        "resampled": bool(did_resample),
        "channel_names": list(channel_names),
    }

    return ExgPreprocessingResult(
        data=processed,
        timestamps=timestamps,
        sampling_rate=output_fs,
        channel_names=channel_names,
        report=report,
    )


def preprocess_eeg(
    extracted_data: Dict[str, Dict[str, Any]],
    **kwargs: Any,
) -> ExgPreprocessingResult:
    """Backward-compatible alias; the signal is interpreted as facial ExG."""
    return preprocess_exg(extracted_data, **kwargs)


def filter_data(
    extracted_data: Dict[str, Dict[str, Any]],
    stream_type: str = "eeg",
    l_freq: Optional[float] = None,
    h_freq: Optional[float] = None,
    *,
    average_reference: bool = False,
    target_fs: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compatibility wrapper returning ``(data, timestamps, sampling_rate)``."""
    if stream_type.strip().lower() != "eeg":
        raise ValueError(
            "The Neurable facial ExG is carried in the LSL 'eeg' stream; "
            "stream_type must be 'eeg'."
        )
    result = preprocess_exg(
        extracted_data,
        low_cut=DEFAULT_LOW_CUT_HZ if l_freq is None else float(l_freq),
        high_cut=DEFAULT_HIGH_CUT_HZ if h_freq is None else float(h_freq),
        average_reference=average_reference,
        target_fs=target_fs,
    )
    return result.data, result.timestamps, result.sampling_rate
