"""Timestamp-based epoching for silent ExG-headphone command trials."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class EpochResult:
    """Epoched ExG plus the acquisition-order information needed for CV."""

    data: np.ndarray
    labels: np.ndarray
    onsets: np.ndarray
    marker_indices: np.ndarray
    trial_indices: np.ndarray
    relative_times: np.ndarray
    rejected: tuple[Dict[str, object], ...]

    def __iter__(self) -> Iterator[np.ndarray]:
        """Allow legacy ``X, y = epoch_data(...)`` unpacking."""
        yield self.data
        yield self.labels


def _validate_inputs(
    filtered_data: np.ndarray,
    data_ts: np.ndarray,
    markers: np.ndarray,
    marker_ts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.asarray(filtered_data, dtype=np.float64)
    timestamps = np.asarray(data_ts, dtype=np.float64).reshape(-1)
    marker_values = np.asarray(markers).reshape(-1)
    marker_timestamps = np.asarray(marker_ts, dtype=np.float64).reshape(-1)

    if data.ndim != 2:
        raise ValueError("filtered_data must have shape (channels, samples).")
    if data.shape[1] != timestamps.size:
        raise ValueError("ExG sample count does not match its timestamps.")
    if marker_values.size != marker_timestamps.size:
        raise ValueError("Marker values do not match marker timestamps.")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("ExG timestamps must be strictly increasing.")
    if not np.isfinite(data).all() or not np.isfinite(timestamps).all():
        raise ValueError("ExG data and timestamps must be finite.")
    return data, timestamps, marker_values, marker_timestamps


def _interpolate_epoch(
    data: np.ndarray,
    data_ts: np.ndarray,
    requested_ts: np.ndarray,
) -> Optional[np.ndarray]:
    """Interpolate all channels on one exact sample grid."""
    if requested_ts[0] < data_ts[0] or requested_ts[-1] > data_ts[-1]:
        return None

    left = max(0, int(np.searchsorted(data_ts, requested_ts[0], side="right")) - 1)
    right = min(
        data_ts.size,
        int(np.searchsorted(data_ts, requested_ts[-1], side="left")) + 1,
    )
    local_ts = data_ts[left:right]
    if local_ts.size < 2:
        return None

    epoch = np.empty((data.shape[0], requested_ts.size), dtype=np.float64)
    for channel_index in range(data.shape[0]):
        epoch[channel_index] = np.interp(
            requested_ts, local_ts, data[channel_index, left:right]
        )
    return epoch


def epoch_data(
    filtered_data: np.ndarray,
    data_ts: np.ndarray,
    markers: np.ndarray,
    marker_ts: np.ndarray,
    fs: float,
    target_markers: Sequence[int],
    tmin: float = 0.0,
    tmax: float = 1.5,
    *,
    baseline: Optional[tuple[float, float]] = None,
) -> EpochResult:
    """Extract silent-command epochs using LSL marker timestamps.

    The acquisition displays each command for 1.5 s and then sends marker 11
    for a 1.5 s fixation.  Therefore, the default interval is ``[0, 1.5)``
    relative to each silent marker (20+). No baseline subtraction is applied by
    default because the continuous 1 Hz high-pass already controls drift.

    ``trial_indices`` counts all target events before boundary rejection. This
    preserves the randomized-complete-block membership used for grouped CV.
    """
    data, timestamps, marker_values, marker_timestamps = _validate_inputs(
        filtered_data, data_ts, markers, marker_ts
    )
    if fs <= 0 or not np.isfinite(fs):
        raise ValueError("fs must be a positive finite sampling rate.")
    if tmax <= tmin:
        raise ValueError("tmax must be greater than tmin.")

    targets = {int(value) for value in target_markers}
    if not targets:
        raise ValueError("target_markers cannot be empty.")

    n_samples = int(round((tmax - tmin) * fs))
    if n_samples < 2:
        raise ValueError("The requested epoch contains fewer than two samples.")
    relative_times = tmin + np.arange(n_samples, dtype=float) / fs

    if baseline is not None:
        baseline_start, baseline_end = map(float, baseline)
        if not baseline_start < baseline_end:
            raise ValueError("baseline must be an increasing (start, end) pair.")
        baseline_count = int(round((baseline_end - baseline_start) * fs))
        if baseline_count < 1:
            raise ValueError("The baseline interval contains no samples.")
        baseline_times = baseline_start + np.arange(baseline_count) / fs
    else:
        baseline_times = None

    epochs: list[np.ndarray] = []
    labels: list[int] = []
    onsets: list[float] = []
    accepted_marker_indices: list[int] = []
    accepted_trial_indices: list[int] = []
    rejected: list[Dict[str, object]] = []

    target_trial_index = -1
    for marker_index, (raw_value, onset) in enumerate(
        zip(marker_values, marker_timestamps)
    ):
        try:
            marker_value = int(raw_value)
        except (TypeError, ValueError):
            continue
        if marker_value not in targets:
            continue

        target_trial_index += 1
        requested_ts = onset + relative_times
        epoch = _interpolate_epoch(data, timestamps, requested_ts)
        if epoch is None:
            rejected.append(
                {
                    "trial_index": target_trial_index,
                    "marker_index": marker_index,
                    "marker": marker_value,
                    "onset": float(onset),
                    "reason": "epoch_outside_eeg_boundaries",
                }
            )
            continue

        if baseline_times is not None:
            baseline_epoch = _interpolate_epoch(
                data, timestamps, onset + baseline_times
            )
            if baseline_epoch is None:
                rejected.append(
                    {
                        "trial_index": target_trial_index,
                        "marker_index": marker_index,
                        "marker": marker_value,
                        "onset": float(onset),
                        "reason": "baseline_outside_eeg_boundaries",
                    }
                )
                continue
            epoch = epoch - baseline_epoch.mean(axis=1, keepdims=True)

        if not np.isfinite(epoch).all():
            rejected.append(
                {
                    "trial_index": target_trial_index,
                    "marker_index": marker_index,
                    "marker": marker_value,
                    "onset": float(onset),
                    "reason": "nonfinite_epoch",
                }
            )
            continue

        epochs.append(epoch)
        labels.append(marker_value)
        onsets.append(float(onset))
        accepted_marker_indices.append(marker_index)
        accepted_trial_indices.append(target_trial_index)

    if not epochs:
        raise ValueError(
            "No silent-command epochs were extracted. Verify the XDF marker "
            "stream and metadata silent-marker mapping."
        )

    return EpochResult(
        data=np.stack(epochs, axis=0),
        labels=np.asarray(labels, dtype=np.int64),
        onsets=np.asarray(onsets, dtype=np.float64),
        marker_indices=np.asarray(accepted_marker_indices, dtype=np.int64),
        trial_indices=np.asarray(accepted_trial_indices, dtype=np.int64),
        relative_times=relative_times,
        rejected=tuple(rejected),
    )
