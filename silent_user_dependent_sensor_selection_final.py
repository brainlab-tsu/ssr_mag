"""Nested forward sensor selection for user-dependent OPM silent speech.

This implementation provides an unbiased estimate of accuracy for each sensor
count. The eight outer folds are used only for final evaluation. Within every
outer-training partition, an inner cross-validation loop first selects the
temporal onset and then performs grouped forward selection, where one physical
sensor contributes its two measurement channels. The outer-test fold is never
used to select the onset, sensors, scaler, or classifier.

The default analysis matches the primary OPM command experiment:

* 1--50 Hz preprocessing;
* 1.5-second silent-command epochs;
* 20 physical sensors and two channels per sensor;
* off-diagonal covariance features;
* fold-wise StandardScaler and RidgeClassifier; and
* eight-fold shuffled stratified outer cross-validation.

The output keeps the ``acc``, ``combo``, and ``conf_matrix`` fields used by the
existing plotting code. ``acc`` and ``conf_matrix`` come exclusively from
outer-fold predictions. ``combo`` is a final descriptive ranking selected by
inner CV on all participant trials after nested evaluation and is not used to
calculate the reported accuracy.

The script is designed for both Spyder and terminal execution. Edit ``CONFIG``
for routine Spyder use, or run ``python silent_user_dependent_sensor_selection.py
--help`` for terminal options.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from get_data import do_preprocessing, epoch_data, load_data


SCRIPT_DIR = Path(__file__).resolve().parent


SENSOR_NAMES = (
    "LFE1",
    "LFE2",
    "LFE3",
    "LBE1",
    "LBE2",
    "LBE3",
    "LBO",
    "LCH1",
    "LCH2",
    "LCH3",
    "RFE1",
    "RFE2",
    "RFE3",
    "RBE1",
    "RBE2",
    "RBE3",
    "RBO",
    "RCH1",
    "RCH2",
    "RCH3",
)


@dataclass(frozen=True)
class SensorSelectionConfig:
    """Editable configuration for the complete analysis."""

    data_dir: Path = SCRIPT_DIR / "OPM_data"
    results_file: Path = (
        SCRIPT_DIR
        / "derivatives"
        / "performance_metrics_sensor_selection_final.npz"
    )

    calibration_factor: float = 0.0027
    expected_sampling_rate_hz: float = 2_000.0
    frequency_band_hz: tuple[float, float] = (1.0, 50.0)
    epoch_duration_seconds: float = 1.5

    # These reproduce the original candidate offsets: 0--1,200 samples in
    # 100-sample increments. At 2 kHz, this corresponds to 0--0.60 seconds.
    onset_samples: tuple[int, ...] = tuple(range(0, 1_300, 100))

    number_sensors: int = 20
    channels_per_sensor: int = 2
    sensor_names: tuple[str, ...] = SENSOR_NAMES

    outer_folds: int = 8
    inner_folds: int = 4
    random_state: int = 42

    # Candidate configurations at a single forward-selection step are
    # independent and share read-only arrays, so threaded joblib workers avoid
    # repeatedly copying the covariance cache between Windows processes.
    n_jobs: int = min(12, os.cpu_count() or 1)

    # A checkpoint is written after every participant. When resume=True, a
    # compatible checkpoint is loaded and completed participants are skipped.
    resume: bool = True
    fit_final_descriptive_ranking: bool = True


CONFIG = SensorSelectionConfig()


def validate_config(config: SensorSelectionConfig) -> None:
    """Validate scientific and execution settings before loading data."""

    if config.calibration_factor <= 0:
        raise ValueError("calibration_factor must be positive.")
    if config.expected_sampling_rate_hz <= 0:
        raise ValueError("expected_sampling_rate_hz must be positive.")
    low, high = config.frequency_band_hz
    if not 0 <= low < high < config.expected_sampling_rate_hz / 2:
        raise ValueError(
            "frequency_band_hz must satisfy 0 <= low < high < Nyquist."
        )
    if config.epoch_duration_seconds <= 0:
        raise ValueError("epoch_duration_seconds must be positive.")
    if not config.onset_samples:
        raise ValueError("At least one candidate onset is required.")
    if tuple(sorted(set(config.onset_samples))) != config.onset_samples:
        raise ValueError("onset_samples must be unique and sorted.")
    if min(config.onset_samples) < 0:
        raise ValueError("onset_samples cannot contain negative values.")
    if config.number_sensors < 1 or config.channels_per_sensor < 1:
        raise ValueError("Sensor and channel counts must be positive.")
    if len(config.sensor_names) != config.number_sensors:
        raise ValueError(
            "sensor_names must contain exactly number_sensors entries."
        )
    if config.outer_folds < 2 or config.inner_folds < 2:
        raise ValueError("outer_folds and inner_folds must be at least two.")
    if config.n_jobs == 0:
        raise ValueError("n_jobs cannot be zero.")


def _single_sampling_rate(value: Any, expected: float) -> float:
    """Return one validated sampling rate from scalar or array-like input."""

    values = np.asarray(value, dtype=float).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("The loaded sampling rate is empty or non-finite.")
    if not np.allclose(values, values[0]):
        raise ValueError(f"Inconsistent sampling rates were loaded: {values}.")

    sampling_rate = float(values[0])
    if not np.isclose(sampling_rate, expected):
        raise ValueError(
            f"Expected {expected:g} Hz data, received {sampling_rate:g} Hz."
        )
    return sampling_rate


def _decode_labels(values: Sequence[Any]) -> np.ndarray:
    labels: list[str] = []
    for value in np.asarray(values).reshape(-1):
        if isinstance(value, (bytes, np.bytes_)):
            labels.append(value.decode("utf-8"))
        else:
            labels.append(str(value))
    return np.asarray(labels, dtype=str)


def remove_fixation_and_balance(
    trials: np.ndarray,
    labels: np.ndarray,
    *,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove fixation trials, then balance command classes deterministically."""

    trials = np.asarray(trials, dtype=float)
    labels = _decode_labels(labels)
    if trials.ndim != 3:
        raise ValueError(
            "Expected trials with shape (trials, channels, samples), "
            f"received {trials.shape}."
        )
    if trials.shape[0] != labels.size:
        raise ValueError("The number of trials and labels does not match.")

    command_mask = labels != "+"
    trials = trials[command_mask]
    labels = labels[command_mask]

    classes, counts = np.unique(labels, return_counts=True)
    if classes.size < 2:
        raise ValueError("At least two non-fixation command classes are required.")

    if np.all(counts == counts[0]):
        return trials, labels

    rng = np.random.default_rng(random_state)
    target_count = int(counts.min())
    retained: list[np.ndarray] = []
    for class_label in classes:
        class_indices = np.flatnonzero(labels == class_label)
        retained.append(
            rng.choice(class_indices, size=target_count, replace=False)
        )

    retained_indices = np.concatenate(retained)
    rng.shuffle(retained_indices)
    return trials[retained_indices], labels[retained_indices]


def load_participant_trials(
    participant_dir: Path,
    config: SensorSelectionConfig,
    *,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Load, calibrate, filter, epoch, and balance one participant."""

    data, loaded_fs, starts, timestamps, raw_labels = load_data(
        str(participant_dir)
    )
    sampling_rate = _single_sampling_rate(
        loaded_fs,
        config.expected_sampling_rate_hz,
    )

    data = np.asarray(data, dtype=float)
    expected_channels = config.number_sensors * config.channels_per_sensor
    if data.ndim != 2 or data.shape[0] != expected_channels:
        raise ValueError(
            f"{participant_dir.name}: expected {expected_channels} channels "
            f"({config.number_sensors} sensors x "
            f"{config.channels_per_sensor} channels), received {data.shape}."
        )

    starts = np.asarray(starts, dtype=float).reshape(-1)
    if starts.size == 0 or not np.isfinite(starts[0]):
        raise ValueError(f"{participant_dir.name}: invalid recording start time.")
    relative_timestamps = np.asarray(timestamps, dtype=float) - starts[0]

    calibrated_data = data / config.calibration_factor
    filtered_data = do_preprocessing(
        calibrated_data,
        sampling_rate,
        list(config.frequency_band_hz),
        "bandpass",
    )
    trials, labels = epoch_data(
        filtered_data,
        sampling_rate,
        raw_labels,
        relative_timestamps,
        config.epoch_duration_seconds,
    )
    trials, labels = remove_fixation_and_balance(
        trials,
        labels,
        random_state=random_state,
    )

    classes, counts = np.unique(labels, return_counts=True)
    if counts.min() < config.outer_folds:
        raise ValueError(
            f"{participant_dir.name}: the smallest class has only "
            f"{counts.min()} trials, fewer than outer_folds={config.outer_folds}."
        )

    # A conservative check for the smallest class in an outer-training fold.
    minimum_outer_training_count = int(
        counts.min() - np.ceil(counts.min() / config.outer_folds)
    )
    if minimum_outer_training_count < config.inner_folds:
        raise ValueError(
            f"{participant_dir.name}: an outer-training partition may contain "
            f"only {minimum_outer_training_count} trials in its smallest class, "
            f"fewer than inner_folds={config.inner_folds}."
        )

    print(
        f"  trials={trials.shape[0]}, channels={trials.shape[1]}, "
        f"samples={trials.shape[2]}, classes={classes.size}, "
        f"counts={counts.tolist()}"
    )
    return trials, labels, sampling_rate


def precompute_trial_covariances(
    trials: np.ndarray,
    onset_samples: Sequence[int],
) -> dict[int, np.ndarray]:
    """Cache full-channel trial covariance matrices for every candidate onset.

    A covariance submatrix is mathematically identical to recomputing
    covariance after selecting those channels. Caching the full matrices
    therefore preserves the original feature definition while avoiding repeated
    covariance calculations for millions of candidate sensor subsets.
    """

    trials = np.asarray(trials, dtype=float)
    if trials.ndim != 3:
        raise ValueError("trials must have shape (trials, channels, samples).")

    number_samples = trials.shape[-1]
    valid_onsets = tuple(int(value) for value in onset_samples)
    if max(valid_onsets) >= number_samples - 1:
        raise ValueError(
            f"The latest onset ({max(valid_onsets)}) leaves fewer than two "
            f"samples in an epoch of length {number_samples}."
        )

    cache: dict[int, np.ndarray] = {}
    for onset_index, onset in enumerate(valid_onsets, start=1):
        print(
            f"  covariance cache: onset {onset_index}/{len(valid_onsets)} "
            f"({onset} samples)"
        )
        covariance_matrices = np.stack(
            [
                np.cov(trial[:, onset:], rowvar=True, ddof=1)
                for trial in trials
            ],
            axis=0,
        )
        if not np.all(np.isfinite(covariance_matrices)):
            raise ValueError(
                f"Non-finite covariance values were produced at onset {onset}."
            )
        cache[onset] = covariance_matrices
    return cache


def sensor_channels(
    sensor_indices: Sequence[int],
    *,
    number_sensors: int,
    channels_per_sensor: int,
) -> np.ndarray:
    """Map physical sensor indices to their contiguous measurement channels."""

    sensors = np.asarray(sensor_indices, dtype=int).reshape(-1)
    if sensors.size == 0:
        raise ValueError("At least one sensor must be selected.")
    if np.unique(sensors).size != sensors.size:
        raise ValueError("sensor_indices contains duplicates.")
    if sensors.min() < 0 or sensors.max() >= number_sensors:
        raise IndexError(
            f"Sensor indices must fall in [0, {number_sensors - 1}]."
        )

    return np.concatenate(
        [
            np.arange(
                sensor * channels_per_sensor,
                (sensor + 1) * channels_per_sensor,
                dtype=int,
            )
            for sensor in sensors
        ]
    )


def covariance_features_from_cache(
    covariance_matrices: np.ndarray,
    sensor_indices: Sequence[int],
    *,
    number_sensors: int,
    channels_per_sensor: int,
) -> np.ndarray:
    """Extract unique off-diagonal covariance terms for selected sensors."""

    covariance_matrices = np.asarray(covariance_matrices, dtype=float)
    expected_channels = number_sensors * channels_per_sensor
    if covariance_matrices.ndim != 3 or covariance_matrices.shape[1:] != (
        expected_channels,
        expected_channels,
    ):
        raise ValueError(
            "Expected covariance matrices with shape "
            f"(trials, {expected_channels}, {expected_channels}), received "
            f"{covariance_matrices.shape}."
        )

    channels = sensor_channels(
        sensor_indices,
        number_sensors=number_sensors,
        channels_per_sensor=channels_per_sensor,
    )
    submatrices = covariance_matrices[:, channels][:, :, channels]
    upper = np.triu_indices(channels.size, k=1)
    features = submatrices[:, upper[0], upper[1]]
    if features.ndim != 2 or features.shape[1] < 1:
        raise RuntimeError("Covariance feature extraction produced no features.")
    return features


def make_stratified_splits(
    labels: np.ndarray,
    *,
    number_folds: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return deterministic shuffled stratified folds."""

    labels = np.asarray(labels).reshape(-1)
    dummy = np.zeros((labels.size, 1), dtype=float)
    splitter = StratifiedKFold(
        n_splits=number_folds,
        shuffle=True,
        random_state=random_state,
    )
    return list(splitter.split(dummy, labels))


def cross_validated_ridge_accuracy(
    covariance_matrices: np.ndarray,
    labels: np.ndarray,
    sensor_indices: Sequence[int],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    number_sensors: int,
    channels_per_sensor: int,
) -> float:
    """Score one candidate using only the supplied training/validation splits."""

    features = covariance_features_from_cache(
        covariance_matrices,
        sensor_indices,
        number_sensors=number_sensors,
        channels_per_sensor=channels_per_sensor,
    )
    labels = np.asarray(labels).reshape(-1)
    fold_accuracies: list[float] = []

    # Each candidate is already parallelized at a higher level. Restrict BLAS
    # to one thread to prevent severe nested-thread oversubscription.
    with threadpool_limits(limits=1):
        for training_indices, validation_indices in splits:
            scaler = StandardScaler()
            training_features = scaler.fit_transform(
                features[training_indices]
            )
            validation_features = scaler.transform(
                features[validation_indices]
            )
            classifier = RidgeClassifier()
            classifier.fit(training_features, labels[training_indices])
            predictions = classifier.predict(validation_features)
            fold_accuracies.append(
                accuracy_score(labels[validation_indices], predictions)
            )

    return float(np.mean(fold_accuracies))


def select_onset_with_inner_cv(
    covariance_cache: Mapping[int, np.ndarray],
    labels: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    number_sensors: int,
    channels_per_sensor: int,
    n_jobs: int,
) -> tuple[int, dict[int, float]]:
    """Select one onset from inner-CV scores using all physical sensors."""

    onsets = sorted(int(onset) for onset in covariance_cache)
    all_sensors = tuple(range(number_sensors))
    scores = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(cross_validated_ridge_accuracy)(
            covariance_cache[onset],
            labels,
            all_sensors,
            splits,
            number_sensors=number_sensors,
            channels_per_sensor=channels_per_sensor,
        )
        for onset in onsets
    )
    score_by_onset = {
        onset: float(score) for onset, score in zip(onsets, scores)
    }

    # np.argmax returns the first maximum, providing a deterministic preference
    # for the earliest onset when scores are tied.
    best_position = int(np.argmax(np.asarray(scores, dtype=float)))
    return onsets[best_position], score_by_onset


def forward_select_with_inner_cv(
    covariance_matrices: np.ndarray,
    labels: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    number_sensors: int,
    channels_per_sensor: int,
    n_jobs: int,
    progress_prefix: str = "",
) -> tuple[list[int], list[float]]:
    """Select a complete nested sensor order from inner-CV accuracy."""

    selected: list[int] = []
    inner_accuracies: list[float] = []

    for sensor_count in range(1, number_sensors + 1):
        candidates = [
            sensor for sensor in range(number_sensors) if sensor not in selected
        ]
        candidate_sets = [tuple(selected + [sensor]) for sensor in candidates]
        candidate_scores = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(cross_validated_ridge_accuracy)(
                covariance_matrices,
                labels,
                sensor_set,
                splits,
                number_sensors=number_sensors,
                channels_per_sensor=channels_per_sensor,
            )
            for sensor_set in candidate_sets
        )

        # Candidate sensors are ordered numerically, so the first maximum gives
        # a deterministic lower-index tie break.
        best_position = int(
            np.argmax(np.asarray(candidate_scores, dtype=float))
        )
        selected.append(candidates[best_position])
        inner_accuracies.append(float(candidate_scores[best_position]))
        print(
            f"{progress_prefix}inner selection {sensor_count:02d}/"
            f"{number_sensors}: sensor={selected[-1]:02d}, "
            f"accuracy={inner_accuracies[-1]:.4f}"
        )

    return selected, inner_accuracies


def fit_outer_model(
    training_covariances: np.ndarray,
    training_labels: np.ndarray,
    test_covariances: np.ndarray,
    sensor_indices: Sequence[int],
    *,
    number_sensors: int,
    channels_per_sensor: int,
) -> np.ndarray:
    """Fit one outer-fold model and predict the untouched outer-test fold."""

    training_features = covariance_features_from_cache(
        training_covariances,
        sensor_indices,
        number_sensors=number_sensors,
        channels_per_sensor=channels_per_sensor,
    )
    test_features = covariance_features_from_cache(
        test_covariances,
        sensor_indices,
        number_sensors=number_sensors,
        channels_per_sensor=channels_per_sensor,
    )

    with threadpool_limits(limits=1):
        scaler = StandardScaler()
        training_features = scaler.fit_transform(training_features)
        test_features = scaler.transform(test_features)
        classifier = RidgeClassifier()
        classifier.fit(training_features, training_labels)
        return np.asarray(classifier.predict(test_features))


def nested_sensor_selection(
    covariance_cache: Mapping[int, np.ndarray],
    labels: np.ndarray,
    *,
    number_sensors: int,
    channels_per_sensor: int,
    outer_folds: int,
    inner_folds: int,
    random_state: int,
    n_jobs: int,
    fit_final_descriptive_ranking: bool = True,
) -> dict[str, Any]:
    """Run unbiased nested onset and forward sensor selection for one user."""

    labels = np.asarray(labels).reshape(-1)
    class_labels = np.unique(labels)
    number_trials = labels.size

    for onset, matrices in covariance_cache.items():
        if np.asarray(matrices).shape[0] != number_trials:
            raise ValueError(
                f"Onset {onset} contains a different number of trials than labels."
            )

    outer_splits = make_stratified_splits(
        labels,
        number_folds=outer_folds,
        random_state=random_state,
    )
    fold_accuracy = np.full((outer_folds, number_sensors), np.nan, dtype=float)
    predictions_by_sensor_count = [
        np.empty(number_trials, dtype=labels.dtype)
        for _ in range(number_sensors)
    ]
    prediction_coverage = [
        np.zeros(number_trials, dtype=bool) for _ in range(number_sensors)
    ]

    selected_onsets: list[int] = []
    onset_scores_by_fold: list[dict[int, float]] = []
    selected_sequences_by_fold: list[list[int]] = []
    inner_accuracy_by_fold: list[list[float]] = []

    for fold_index, (outer_training, outer_test) in enumerate(
        outer_splits,
        start=1,
    ):
        print(f"\n  outer fold {fold_index}/{outer_folds}")
        training_labels = labels[outer_training]
        inner_splits = make_stratified_splits(
            training_labels,
            number_folds=inner_folds,
            random_state=random_state + fold_index,
        )
        training_cache = {
            onset: np.asarray(matrices)[outer_training]
            for onset, matrices in covariance_cache.items()
        }

        selected_onset, onset_scores = select_onset_with_inner_cv(
            training_cache,
            training_labels,
            inner_splits,
            number_sensors=number_sensors,
            channels_per_sensor=channels_per_sensor,
            n_jobs=n_jobs,
        )
        print(
            f"    selected onset={selected_onset} samples "
            f"(inner accuracy={onset_scores[selected_onset]:.4f})"
        )
        selected_sequence, inner_accuracies = forward_select_with_inner_cv(
            training_cache[selected_onset],
            training_labels,
            inner_splits,
            number_sensors=number_sensors,
            channels_per_sensor=channels_per_sensor,
            n_jobs=n_jobs,
            progress_prefix="    ",
        )

        selected_onsets.append(selected_onset)
        onset_scores_by_fold.append(onset_scores)
        selected_sequences_by_fold.append(selected_sequence)
        inner_accuracy_by_fold.append(inner_accuracies)

        full_covariances = np.asarray(covariance_cache[selected_onset])
        for sensor_count in range(1, number_sensors + 1):
            selected_sensors = selected_sequence[:sensor_count]
            predictions = fit_outer_model(
                full_covariances[outer_training],
                training_labels,
                full_covariances[outer_test],
                selected_sensors,
                number_sensors=number_sensors,
                channels_per_sensor=channels_per_sensor,
            )
            predictions_by_sensor_count[sensor_count - 1][outer_test] = predictions
            prediction_coverage[sensor_count - 1][outer_test] = True
            fold_accuracy[fold_index - 1, sensor_count - 1] = accuracy_score(
                labels[outer_test],
                predictions,
            )

    if not all(mask.all() for mask in prediction_coverage):
        raise RuntimeError("Outer-fold predictions do not cover every trial.")

    accuracy = np.mean(fold_accuracy, axis=0)
    accuracy_sd = np.std(fold_accuracy, axis=0, ddof=0)
    confusion_matrices = [
        confusion_matrix(
            labels,
            predictions,
            labels=class_labels,
        )
        for predictions in predictions_by_sensor_count
    ]

    final_onset: int | None = None
    final_onset_scores: dict[int, float] | None = None
    final_sequence: list[int] | None = None
    final_inner_accuracy: list[float] | None = None

    if fit_final_descriptive_ranking:
        print("\n  selecting final descriptive ranking from all trials")
        final_splits = make_stratified_splits(
            labels,
            number_folds=inner_folds,
            random_state=random_state + 100_000,
        )
        final_onset, final_onset_scores = select_onset_with_inner_cv(
            covariance_cache,
            labels,
            final_splits,
            number_sensors=number_sensors,
            channels_per_sensor=channels_per_sensor,
            n_jobs=n_jobs,
        )
        final_sequence, final_inner_accuracy = forward_select_with_inner_cv(
            np.asarray(covariance_cache[final_onset]),
            labels,
            final_splits,
            number_sensors=number_sensors,
            channels_per_sensor=channels_per_sensor,
            n_jobs=n_jobs,
            progress_prefix="    final ",
        )

    # ``combo`` remains compatible with the existing plot code. It describes
    # the all-data final ranking, not the fold-specific combinations that
    # produced the nested outer accuracy.
    combinations = (
        [final_sequence[:count] for count in range(1, number_sensors + 1)]
        if final_sequence is not None
        else []
    )

    selection_count = np.zeros((number_sensors, number_sensors), dtype=int)
    mean_selection_rank = np.full(number_sensors, np.nan, dtype=float)
    ranks_by_sensor: list[list[int]] = [[] for _ in range(number_sensors)]
    for sequence in selected_sequences_by_fold:
        for rank, sensor in enumerate(sequence, start=1):
            ranks_by_sensor[sensor].append(rank)
        for sensor_count in range(1, number_sensors + 1):
            selection_count[sensor_count - 1, sequence[:sensor_count]] += 1
    for sensor, ranks in enumerate(ranks_by_sensor):
        if ranks:
            mean_selection_rank[sensor] = float(np.mean(ranks))

    return {
        # Backward-compatible fields used by existing figure code.
        "acc": accuracy,
        "acc_sd": accuracy_sd,
        "combo": combinations,
        "conf_matrix": confusion_matrices,
        # Full nested-evaluation record.
        "fold_acc": fold_accuracy,
        "class_labels": class_labels,
        "oof_predictions": predictions_by_sensor_count,
        "selected_onset_samples_by_fold": np.asarray(
            selected_onsets,
            dtype=int,
        ),
        "onset_inner_accuracy_by_fold": onset_scores_by_fold,
        "selected_sensor_sequence_by_fold": selected_sequences_by_fold,
        "sensor_inner_accuracy_by_fold": inner_accuracy_by_fold,
        "selection_count_by_sensor_count": selection_count,
        "mean_selection_rank": mean_selection_rank,
        # Descriptive all-data selection; never used for outer accuracy.
        "final_onset_samples": final_onset,
        "final_onset_inner_accuracy": final_onset_scores,
        "final_sensor_sequence": final_sequence,
        "final_sensor_inner_accuracy": final_inner_accuracy,
        "performance_note": (
            "acc, acc_sd, fold_acc, conf_matrix, and oof_predictions are from "
            "outer-test predictions. Final onset and sensor sequence are "
            "descriptive selections made after evaluation and were not used "
            "to calculate reported accuracy."
        ),
    }


def _scientific_config(config: SensorSelectionConfig) -> dict[str, Any]:
    """Return the settings that must match before a run can resume."""

    return {
        "calibration_factor": config.calibration_factor,
        "expected_sampling_rate_hz": config.expected_sampling_rate_hz,
        "frequency_band_hz": list(config.frequency_band_hz),
        "epoch_duration_seconds": config.epoch_duration_seconds,
        "onset_samples": list(config.onset_samples),
        "number_sensors": config.number_sensors,
        "channels_per_sensor": config.channels_per_sensor,
        "sensor_names": list(config.sensor_names),
        "outer_folds": config.outer_folds,
        "inner_folds": config.inner_folds,
        "random_state": config.random_state,
        "fit_final_descriptive_ranking": config.fit_final_descriptive_ranking,
    }


def _object_scalar(value: Any) -> np.ndarray:
    result = np.empty((), dtype=object)
    result[()] = value
    return result


def load_compatible_checkpoint(
    config: SensorSelectionConfig,
) -> dict[str, dict[str, Any]]:
    """Load a compatible checkpoint when resume is enabled."""

    if not config.resume or not config.results_file.exists():
        return {}

    with np.load(config.results_file, allow_pickle=True) as archive:
        if "schema_version" not in archive or int(
            archive["schema_version"].item()
        ) != 2:
            raise ValueError(
                f"Existing result file {config.results_file} is not a nested-CV "
                "schema-v2 checkpoint. Set CONFIG.resume=False to replace it."
            )
        stored_config = json.loads(str(archive["scientific_config_json"].item()))
        expected_config = _scientific_config(config)
        if stored_config != expected_config:
            raise ValueError(
                "The existing checkpoint was generated with different "
                "scientific settings. Set CONFIG.resume=False or use a new "
                "results_file."
            )
        metrics = archive["performance_metrics"].item()
    if not isinstance(metrics, dict):
        raise TypeError("Checkpoint performance_metrics is not a dictionary.")
    print(
        f"Loaded checkpoint with {len(metrics)} completed participant(s): "
        f"{config.results_file}"
    )
    return metrics


def save_results(
    performance_metrics: Mapping[str, Mapping[str, Any]],
    participant_order: Sequence[str],
    config: SensorSelectionConfig,
) -> None:
    """Atomically save the full checkpoint and a compact group CSV."""

    config.results_file.parent.mkdir(parents=True, exist_ok=True)
    completed = [
        participant
        for participant in participant_order
        if participant in performance_metrics
    ]
    if completed:
        participant_accuracy = np.stack(
            [
                np.asarray(performance_metrics[name]["acc"], dtype=float)
                for name in completed
            ],
            axis=0,
        )
        group_mean_accuracy = np.mean(participant_accuracy, axis=0)
        group_accuracy_sd = np.std(participant_accuracy, axis=0, ddof=0)
    else:
        participant_accuracy = np.empty((0, config.number_sensors))
        group_mean_accuracy = np.full(config.number_sensors, np.nan)
        group_accuracy_sd = np.full(config.number_sensors, np.nan)

    temporary_file = config.results_file.with_name(
        config.results_file.name + ".tmp"
    )
    with temporary_file.open("wb") as file_handle:
        np.savez_compressed(
            file_handle,
            schema_version=np.asarray(2, dtype=int),
            performance_metrics=_object_scalar(dict(performance_metrics)),
            participant_order=np.asarray(participant_order, dtype=str),
            completed_participants=np.asarray(completed, dtype=str),
            participant_accuracy=participant_accuracy,
            group_mean_accuracy=group_mean_accuracy,
            group_accuracy_sd=group_accuracy_sd,
            sensor_names=np.asarray(config.sensor_names, dtype=str),
            scientific_config_json=np.asarray(
                json.dumps(_scientific_config(config), sort_keys=True)
            ),
            complete_config_json=np.asarray(
                json.dumps(
                    {
                        **asdict(config),
                        "data_dir": str(config.data_dir),
                        "results_file": str(config.results_file),
                    },
                    sort_keys=True,
                    default=str,
                )
            ),
        )
    os.replace(temporary_file, config.results_file)

    csv_file = config.results_file.with_name(
        config.results_file.stem + "_group_summary.csv"
    )
    with csv_file.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=(
                "sensor_count",
                "mean_accuracy",
                "sd_across_participants",
                "number_participants",
            ),
        )
        writer.writeheader()
        for sensor_count in range(1, config.number_sensors + 1):
            writer.writerow(
                {
                    "sensor_count": sensor_count,
                    "mean_accuracy": group_mean_accuracy[sensor_count - 1],
                    "sd_across_participants": group_accuracy_sd[
                        sensor_count - 1
                    ],
                    "number_participants": len(completed),
                }
            )


def participant_directories(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir.resolve()}")
    directories = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if not directories:
        raise FileNotFoundError(
            f"No participant directories were found in {data_dir.resolve()}."
        )
    return directories


def run_analysis(
    config: SensorSelectionConfig = CONFIG,
) -> dict[str, dict[str, Any]]:
    """Run or resume the complete participant-specific nested analysis."""

    validate_config(config)
    participants = participant_directories(config.data_dir)
    participant_order = [path.name for path in participants]
    performance_metrics = load_compatible_checkpoint(config)

    print(f"Participants: {len(participants)}")
    print(
        f"Band: {config.frequency_band_hz[0]:g}--"
        f"{config.frequency_band_hz[1]:g} Hz"
    )
    print(
        f"Nested CV: {config.outer_folds} outer x "
        f"{config.inner_folds} inner folds"
    )
    print(f"Parallel candidate workers: {config.n_jobs}")
    total_start = time.perf_counter()

    for participant_index, participant_dir in enumerate(participants, start=1):
        participant_name = participant_dir.name
        if participant_name in performance_metrics:
            print(
                f"\n[{participant_index}/{len(participants)}] "
                f"{participant_name}: already complete, skipping"
            )
            continue

        print(
            f"\n[{participant_index}/{len(participants)}] "
            f"{participant_name}"
        )
        participant_start = time.perf_counter()
        participant_seed = config.random_state + participant_index * 10_000
        trials, labels, sampling_rate = load_participant_trials(
            participant_dir,
            config,
            random_state=participant_seed,
        )
        covariance_cache = precompute_trial_covariances(
            trials,
            config.onset_samples,
        )
        participant_result = nested_sensor_selection(
            covariance_cache,
            labels,
            number_sensors=config.number_sensors,
            channels_per_sensor=config.channels_per_sensor,
            outer_folds=config.outer_folds,
            inner_folds=config.inner_folds,
            # Use the same CV seed for every participant, matching the primary
            # user-dependent analysis. participant_seed is used only for
            # deterministic class balancing above.
            random_state=config.random_state,
            n_jobs=config.n_jobs,
            fit_final_descriptive_ranking=(
                config.fit_final_descriptive_ranking
            ),
        )
        participant_result.update(
            {
                "participant": participant_name,
                "sampling_rate_hz": sampling_rate,
                "frequency_band_hz": config.frequency_band_hz,
                "onset_samples_tested": np.asarray(
                    config.onset_samples,
                    dtype=int,
                ),
                "onset_seconds_tested": np.asarray(
                    config.onset_samples,
                    dtype=float,
                )
                / sampling_rate,
                "sensor_names": np.asarray(config.sensor_names, dtype=str),
                "number_trials": int(labels.size),
                "runtime_seconds": float(
                    time.perf_counter() - participant_start
                ),
            }
        )
        performance_metrics[participant_name] = participant_result
        save_results(performance_metrics, participant_order, config)

        seven_sensor_index = min(6, config.number_sensors - 1)
        print(
            f"  nested accuracy with {seven_sensor_index + 1} sensors: "
            f"{participant_result['acc'][seven_sensor_index]:.4f}"
        )
        print(
            f"  participant runtime: "
            f"{participant_result['runtime_seconds'] / 60:.1f} minutes"
        )

    save_results(performance_metrics, participant_order, config)
    completed_accuracy = np.stack(
        [performance_metrics[name]["acc"] for name in participant_order],
        axis=0,
    )
    group_mean = np.mean(completed_accuracy, axis=0)
    group_sd = np.std(completed_accuracy, axis=0, ddof=0)

    print("\nNested sensor-selection analysis complete")
    if config.number_sensors >= 7:
        print(
            f"Seven-sensor accuracy: {group_mean[6] * 100:.2f}% +/- "
            f"{group_sd[6] * 100:.2f}% across participants"
        )
    print(f"Saved: {config.results_file.resolve()}")
    print(f"Total runtime: {(time.perf_counter() - total_start) / 60:.1f} min")
    return performance_metrics


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=CONFIG.data_dir)
    parser.add_argument("--results-file", type=Path, default=CONFIG.results_file)
    parser.add_argument("--n-jobs", type=int, default=CONFIG.n_jobs)
    parser.add_argument("--outer-folds", type=int, default=CONFIG.outer_folds)
    parser.add_argument("--inner-folds", type=int, default=CONFIG.inner_folds)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore and replace an existing checkpoint.",
    )
    parser.add_argument(
        "--no-final-ranking",
        action="store_true",
        help="Skip the descriptive all-data sensor ranking after nested CV.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    config = replace(
        CONFIG,
        data_dir=args.data_dir.expanduser().resolve(),
        results_file=args.results_file.expanduser().resolve(),
        n_jobs=args.n_jobs,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        resume=not args.overwrite,
        fit_final_descriptive_ranking=not args.no_final_ranking,
    )
    run_analysis(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
