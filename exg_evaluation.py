"""End-to-end evaluation of silent speech from the facial ExG headphone."""

from __future__ import annotations

import json
import os
import pickle
import platform
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import sklearn

from exg_data_loader import EXPECTED_EEG_CHANNELS, load_data
from exg_decoding import build_classifiers, make_cv_splits, run_classifiers
from exg_epoching import EpochResult, epoch_data
from exg_feature_extraction import VALID_FEATURES, extract_feature_matrix
from exg_preprocessing import preprocess_exg


EXPECTED_NEURABLE_SAMPLING_RATE_HZ = 500.0
DEFAULT_EXG_LOW_CUT_HZ = 1.0
DEFAULT_EXG_HIGH_CUT_HZ = 50.0

EXPECTED_COMMANDS: tuple[str, ...] = (
    "Call Mom",
    "Clear Notification",
    "Clear Calendar",
    "Close Camera",
    "Decrease Volume",
    "Increase Volume",
    "Join Meeting",
    "Leave Call",
    "Lock Screen",
    "Mute Microphone",
    "Open Camera",
    "Play Music",
)

COMMAND_ALIASES = {
    "volume down": "Decrease Volume",
    "decrease volume": "Decrease Volume",
    "volume up": "Increase Volume",
    "increase volume": "Increase Volume",
}


def _canonical_command(value: Any) -> str:
    text = " ".join(str(value).strip().split())
    return COMMAND_ALIASES.get(text.casefold(), text)


def _read_metadata(path: str | Path) -> Dict[str, Any]:
    metadata_path = Path(path).expanduser().resolve()
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata JSON does not exist: {metadata_path}")
    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except Exception as exc:
        raise ValueError(f"Could not read metadata {metadata_path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("Metadata JSON must contain one object at its top level.")
    metadata["_metadata_path"] = str(metadata_path)
    return metadata


def _silent_markers(
    metadata: Mapping[str, Any],
) -> tuple[list[str], Dict[int, str]]:
    marker_map = metadata.get("ssr_marker_mapping")
    if not isinstance(marker_map, Mapping):
        raise ValueError("Metadata is missing 'ssr_marker_mapping'.")

    commands_value = metadata.get("commands")
    if isinstance(commands_value, list) and commands_value:
        raw_commands = [str(command) for command in commands_value]
    else:
        raw_commands = [
            str(key)[len("silent_") :]
            for key in marker_map
            if str(key).startswith("silent_")
        ]
    commands = [_canonical_command(command) for command in raw_commands]
    if len(commands) != len(set(commands)):
        raise ValueError("Metadata contains duplicate command names.")

    expected_set = set(EXPECTED_COMMANDS)
    observed_set = set(commands)
    if observed_set != expected_set:
        missing = sorted(expected_set - observed_set)
        unexpected = sorted(observed_set - expected_set)
        details = []
        if missing:
            details.append("missing=" + ", ".join(missing))
        if unexpected:
            details.append("unexpected=" + ", ".join(unexpected))
        raise ValueError(
            "This matched analysis requires the exact 12-command corpus ("
            + "; ".join(details)
            + ")."
        )

    code_to_command: Dict[int, str] = {}
    for raw_command, command in zip(raw_commands, commands):
        key = f"silent_{raw_command}"
        if key not in marker_map:
            raise ValueError(f"Metadata marker mapping is missing {key!r}.")
        code = int(marker_map[key])
        if code in code_to_command:
            raise ValueError(f"Silent marker code {code} is assigned more than once.")
        if code < 20:
            raise ValueError(f"Silent marker {key!r} has invalid code {code}.")
        code_to_command[code] = command

    baseline_code = int(marker_map.get("baseline", 10))
    fixation_code = int(marker_map.get("fixation", marker_map.get("rest", 11)))
    if baseline_code != 10 or fixation_code != 11:
        raise ValueError(
            "Marker metadata does not match the final silent-only acquisition "
            f"protocol (baseline=10, fixation=11): received "
            f"baseline={baseline_code}, fixation={fixation_code}."
        )
    # A fixed class order makes OPM/ExG confusion matrices directly comparable.
    return list(EXPECTED_COMMANDS), code_to_command


def _silent_duration(metadata: Mapping[str, Any], fallback: float) -> float:
    timing = metadata.get("timing_seconds", {})
    if isinstance(timing, Mapping):
        value = timing.get("silent_command_display", timing.get("silent"))
        if value is not None:
            duration = float(value)
            if duration <= 0:
                raise ValueError("Metadata silent-command duration must be positive.")
            return duration
    return float(fallback)


def _verify_trial_sequence(
    epochs: EpochResult,
    metadata: Mapping[str, Any],
    code_to_command: Mapping[int, str],
) -> Optional[list[str]]:
    sequence_value = metadata.get("trial_sequence")
    if not isinstance(sequence_value, list) or not sequence_value:
        return None
    sequence = [_canonical_command(command) for command in sequence_value]

    for marker_code, trial_index in zip(epochs.labels, epochs.trial_indices):
        if trial_index >= len(sequence):
            raise ValueError(
                f"XDF contains trial index {trial_index}, beyond the saved "
                f"sequence length {len(sequence)}."
            )
        observed_command = code_to_command[int(marker_code)]
        expected_command = sequence[int(trial_index)]
        if observed_command != expected_command:
            raise ValueError(
                "Marker order disagrees with the acquisition trial sequence at "
                f"trial {int(trial_index) + 1}: XDF={observed_command!r}, "
                f"metadata={expected_command!r}."
            )
    return sequence


def _complete_block_groups(
    trial_indices: np.ndarray,
    trial_sequence: Optional[Sequence[str]],
    commands: Sequence[str],
) -> tuple[Optional[np.ndarray], str]:
    if trial_sequence is None:
        return None, "metadata has no trial_sequence"

    block_size = len(commands)
    command_set = set(commands)
    full_blocks = len(trial_sequence) // block_size
    for block_index in range(full_blocks):
        start = block_index * block_size
        block = trial_sequence[start : start + block_size]
        if len(block) != block_size or set(block) != command_set:
            return None, "trial_sequence is not organized as randomized complete blocks"

    groups = np.asarray(trial_indices, dtype=np.int64) // block_size
    return groups, "randomized complete acquisition blocks"


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


COMPACT_METRIC_KEYS: tuple[str, ...] = (
    "Accuracy",
    "Accuracy SD",
    "Balanced Accuracy",
    "Balanced Accuracy SD",
    "Macro F1",
    "Macro F1 SD",
    "Weighted F1",
    "Weighted F1 SD",
    "Cohen Kappa",
    "Cohen Kappa SD",
    "Time Taken",
    "Time Taken SD",
    "Successful Folds",
    "Failed Folds",
    "Prediction Coverage",
)


def _compact_metrics(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep nonduplicated performance and quality-control metrics."""
    return {
        key: metrics[key]
        for key in COMPACT_METRIC_KEYS
        if key in metrics
    }


def _metadata_value(
    metadata: Mapping[str, Any], *keys: str
) -> Optional[Any]:
    for key in keys:
        value = metadata.get(key)
        if value is not None and value != "":
            return value
    return None


def _classification_report_from_confusion(
    matrix: np.ndarray,
    commands: Sequence[str],
) -> Dict[str, Any]:
    """Derive a standard classification report from one confusion matrix."""
    confusion = np.asarray(matrix, dtype=np.float64)
    if confusion.shape != (len(commands), len(commands)):
        raise ValueError(
            "Confusion-matrix shape does not match the number of commands: "
            f"{confusion.shape} versus {len(commands)}."
        )

    true_positive = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted > 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) > 0,
    )
    total = float(support.sum())
    weights = support / total if total > 0 else np.zeros_like(support)

    report: Dict[str, Any] = {
        "per_command": {
            str(command): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(round(support[index])),
            }
            for index, command in enumerate(commands)
        },
        "accuracy": (
            float(true_positive.sum() / total) if total > 0 else 0.0
        ),
        "macro_average": {
            "precision": float(np.mean(precision)),
            "recall": float(np.mean(recall)),
            "f1": float(np.mean(f1)),
            "support": int(round(total)),
        },
        "weighted_average": {
            "precision": float(np.sum(precision * weights)),
            "recall": float(np.sum(recall * weights)),
            "f1": float(np.sum(f1 * weights)),
            "support": int(round(total)),
        },
    }
    return report


def _portable_filename(value: Any) -> Optional[str]:
    if value is None or str(value).strip() == "":
        return None
    return Path(str(value)).name


def _build_compact_json_summary(results: Mapping[str, Any]) -> Dict[str, Any]:
    """Build a portable report while the PKL retains full analysis details."""
    analysis = results.get("analysis", {})
    metadata = results.get("session_metadata", {})
    stream = results.get("stream", {})
    preprocessing = results.get("preprocessing", {})
    epoching = results.get("epoching", {})
    classes = results.get("classes", {})
    feature_results = results.get("features", {})
    primary_matched = results.get("primary_matched")
    sensitivity = results.get("sensitivity_analysis", {})
    best_overall = results.get("best_overall")
    outputs = results.get("outputs", {})

    compact_analysis_keys = (
        "pipeline",
        "silent_only",
        "exg_only",
        "lsl_stream_type",
        "expected_sampling_rate_hz",
        "detected_sampling_rate_hz",
        "feature_low_frequency_hz",
        "feature_high_frequency_hz",
        "epoch_tmin_seconds",
        "epoch_tmax_seconds",
        "cv_folds_requested",
        "cv_folds_used",
        "grouped_cv_requested",
        "grouped_cv_used",
        "cv_grouping",
        "random_state",
        "chance_level",
        "selection_metric",
        "primary_feature",
        "primary_classifier",
        "classifiers_discovered",
        "software_versions",
    )
    compact_analysis = {
        key: analysis[key]
        for key in compact_analysis_keys
        if key in analysis
    }
    feature_low_frequency = analysis.get(
        "feature_low_frequency_hz",
        preprocessing.get("applied_low_cut_hz"),
    )
    feature_high_frequency = analysis.get(
        "feature_high_frequency_hz",
        preprocessing.get("applied_high_cut_hz"),
    )
    if feature_low_frequency is not None:
        compact_analysis["feature_low_frequency_hz"] = feature_low_frequency
    if feature_high_frequency is not None:
        compact_analysis["feature_high_frequency_hz"] = feature_high_frequency
    compact_analysis["xdf_file"] = _portable_filename(
        analysis.get("xdf_path")
    )
    compact_analysis["metadata_file"] = _portable_filename(
        analysis.get("metadata_path")
    )

    session = {
        "subject": _metadata_value(
            metadata, "subject_folder_name", "subject", "participant_id"
        ),
        "session": _metadata_value(
            metadata, "session_folder_name", "session", "session_id"
        ),
        "run_id": _metadata_value(metadata, "run_id"),
        "session_status": _metadata_value(metadata, "session_status"),
        "completed_trials": _metadata_value(metadata, "completed_trials"),
        "trials_per_command": _metadata_value(
            metadata, "trials_per_command"
        ),
    }

    compact_epoching = {
        "shape": epoching.get("shape"),
        "accepted_trials": epoching.get("accepted_trials"),
        "recorded_silent_markers": epoching.get("recorded_silent_markers"),
        "rejected_trial_count": len(epoching.get("rejected_trials", [])),
        "rejected_trials": epoching.get("rejected_trials", []),
    }

    feature_leaderboard: Dict[str, Any] = {}
    fallback_frequency_range = (
        (feature_low_frequency, feature_high_frequency)
        if feature_low_frequency is not None
        and feature_high_frequency is not None
        else None
    )
    for feature_name, feature_data in feature_results.items():
        best_model = feature_data.get("best_model")
        summaries = feature_data.get("summary", {})
        best_metrics = summaries.get(best_model, {})
        feature_leaderboard[str(feature_name)] = {
            "matrix_shape": feature_data.get("matrix_shape"),
            "frequency_range_hz": feature_data.get(
                "frequency_range_hz", fallback_frequency_range
            ),
            "classifiers_evaluated": len(summaries),
            "best_classifier": best_model,
            "best_metrics": _compact_metrics(best_metrics),
        }

    compact_best: Optional[Dict[str, Any]] = None
    best_confusion: Optional[Any] = None
    best_report: Optional[Dict[str, Any]] = None
    if isinstance(best_overall, Mapping):
        best_feature = best_overall.get("feature")
        best_model = best_overall.get("model")
        compact_best = {
            "feature": best_feature,
            "classifier": best_model,
            "metrics": _compact_metrics(best_overall),
        }
        try:
            best_confusion = feature_results[best_feature][
                "confusion_matrices"
            ][best_model]
            best_report = _classification_report_from_confusion(
                best_confusion,
                [str(command) for command in classes.get("commands", [])],
            )
        except (KeyError, TypeError, ValueError):
            best_confusion = None
            best_report = None

    compact_primary: Optional[Dict[str, Any]] = None
    primary_confusion: Optional[Any] = None
    primary_report: Optional[Dict[str, Any]] = None
    if isinstance(primary_matched, Mapping):
        primary_feature = primary_matched.get("feature")
        primary_model = primary_matched.get("model")
        compact_primary = {
            "feature": primary_feature,
            "classifier": primary_model,
            "metrics": _compact_metrics(primary_matched),
        }
        try:
            primary_confusion = feature_results[primary_feature][
                "confusion_matrices"
            ][primary_model]
            primary_report = _classification_report_from_confusion(
                primary_confusion,
                [str(command) for command in classes.get("commands", [])],
            )
        except (KeyError, TypeError, ValueError):
            primary_confusion = None
            primary_report = None

    compact_sensitivity = {
        str(name): {
            "feature": value.get("feature"),
            "classifier": value.get("model"),
            "metrics": _compact_metrics(value),
        }
        for name, value in sensitivity.items()
        if isinstance(value, Mapping)
    }

    return {
        "summary_format_version": 3,
        "analysis": compact_analysis,
        "session": session,
        "stream": stream,
        "preprocessing": preprocessing,
        "epoching": compact_epoching,
        "classes": classes,
        "feature_leaderboard": feature_leaderboard,
        "primary_matched": compact_primary,
        "primary_matched_confusion_matrix": primary_confusion,
        "primary_matched_classification_report": primary_report,
        "sensitivity_analysis": compact_sensitivity,
        "overall_best": compact_best,
        "overall_best_confusion_matrix": best_confusion,
        "overall_best_classification_report": best_report,
        "output_files": {
            "pickle": _portable_filename(outputs.get("pickle_path")),
            "json_summary": _portable_filename(
                outputs.get("json_summary_path")
            ),
        },
    }


def _atomic_pickle_dump(value: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _atomic_json_dump(value: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(value), handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def regenerate_compact_json_summary(
    pickle_path: str | Path,
) -> Path:
    """Rebuild a compact JSON from a PKL created by this analysis pipeline."""
    result_path = Path(pickle_path).expanduser().resolve()
    if not result_path.is_file():
        raise FileNotFoundError(f"Result PKL does not exist: {result_path}")
    with result_path.open("rb") as handle:
        results = pickle.load(handle)
    if not isinstance(results, Mapping):
        raise ValueError(f"Result PKL is not a results mapping: {result_path}")

    summary_path = result_path.with_name(result_path.stem + "_summary.json")
    _atomic_json_dump(_build_compact_json_summary(results), summary_path)
    return summary_path


def run_exg_evaluation(
    file_path: str | Path,
    metadata_path: str | Path,
    features_to_test: Sequence[str],
    *,
    cv_folds: int = 8,
    epoch_tmin: float = 0.0,
    epoch_tmax: Optional[float] = None,
    low_cut: float = DEFAULT_EXG_LOW_CUT_HZ,
    high_cut: float = DEFAULT_EXG_HIGH_CUT_HZ,
    target_fs: Optional[float] = None,
    expected_sampling_rate: float = EXPECTED_NEURABLE_SAMPLING_RATE_HZ,
    sampling_rate_tolerance: float = 0.05,
    average_reference: bool = False,
    grouped_cv: bool = False,
    random_state: int = 42,
    model_names: Optional[Sequence[str]] = None,
    results_save_path: str | Path = "silent_exg_results.pkl",
    verbose_features: bool = False,
    print_final_summary: bool = True,
) -> Dict[str, Any]:
    """Run the OPM-matched primary and ExG sensitivity analyses.

    The primary estimate is always ordinary off-diagonal covariance plus
    RidgeClassifier. The other feature/classifier results are saved only as a
    post hoc sensitivity analysis and never replace the primary estimate.
    """
    xdf_path = Path(file_path).expanduser().resolve()
    metadata = _read_metadata(metadata_path)
    commands, code_to_command = _silent_markers(metadata)

    expected_channels = int(metadata.get("expected_eeg_channels", EXPECTED_EEG_CHANNELS))
    if expected_channels != EXPECTED_EEG_CHANNELS:
        raise ValueError(
            f"This pipeline expects {EXPECTED_EEG_CHANNELS} ExG channels, while "
            f"metadata specifies {expected_channels}."
        )

    feature_names = [str(name).lower().strip() for name in features_to_test]
    feature_names = list(dict.fromkeys(feature_names))
    if not feature_names:
        raise ValueError("features_to_test cannot be empty.")
    invalid_features = [name for name in feature_names if name not in VALID_FEATURES]
    if invalid_features:
        raise ValueError(
            "Unknown features: "
            + ", ".join(invalid_features)
            + ". Valid features: "
            + ", ".join(VALID_FEATURES)
        )
    if "covar" not in feature_names:
        feature_names.insert(0, "covar")

    duration = _silent_duration(metadata, fallback=1.5)
    requested_tmax = duration if epoch_tmax is None else float(epoch_tmax)
    if requested_tmax > duration + 1e-9:
        raise ValueError(
            f"epoch_tmax={requested_tmax} extends beyond the {duration:.3f} s "
            "silent-command display and would include fixation."
        )

    print(f"\nLoading facial ExG-headphone recording: {xdf_path}")
    session_data = load_data(
        xdf_path, expected_eeg_channels=expected_channels
    )

    detected_sampling_rate = float(
        session_data["eeg"].get("effective_srate", 0.0)
    )
    if expected_sampling_rate <= 0:
        raise ValueError("expected_sampling_rate must be positive.")
    if not 0 < sampling_rate_tolerance < 1:
        raise ValueError("sampling_rate_tolerance must be between 0 and 1.")
    relative_rate_error = abs(
        detected_sampling_rate - expected_sampling_rate
    ) / expected_sampling_rate
    if relative_rate_error > sampling_rate_tolerance:
        raise ValueError(
            f"Expected an approximately {expected_sampling_rate:.1f} Hz Neurable "
            f"stream, but XDF timestamps indicate {detected_sampling_rate:.3f} Hz. "
            "Verify that the correct headphone stream was recorded."
        )

    preprocessing = preprocess_exg(
        session_data,
        low_cut=low_cut,
        high_cut=high_cut,
        filter_order=5,
        target_fs=target_fs,
        average_reference=average_reference,
    )
    feature_low_frequency = float(
        preprocessing.report["applied_low_cut_hz"]
    )
    feature_high_frequency = float(
        preprocessing.report["applied_high_cut_hz"]
    )
    print(
        f"Facial ExG: {preprocessing.data.shape[0]} channels, "
        f"{preprocessing.sampling_rate:.3f} Hz after preprocessing; "
        f"band={feature_low_frequency:g}–{feature_high_frequency:g} Hz"
    )

    epochs = epoch_data(
        filtered_data=preprocessing.data,
        data_ts=preprocessing.timestamps,
        markers=session_data["markers"]["data"],
        marker_ts=session_data["markers"]["ts"],
        fs=preprocessing.sampling_rate,
        target_markers=list(code_to_command),
        tmin=float(epoch_tmin),
        tmax=requested_tmax,
    )
    trial_sequence = _verify_trial_sequence(epochs, metadata, code_to_command)

    recorded_target_events = int(epochs.data.shape[0] + len(epochs.rejected))
    session_status = str(metadata.get("session_status", "")).strip().lower()
    metadata_completed_trials = metadata.get("completed_trials")
    if session_status == "completed" and metadata_completed_trials is not None:
        expected_completed_trials = int(metadata_completed_trials)
        if recorded_target_events != expected_completed_trials:
            raise ValueError(
                "Completed-session trial count mismatch: XDF contains "
                f"{recorded_target_events} silent markers, while metadata records "
                f"{expected_completed_trials}. The LabRecorder file may have been "
                "started late or stopped too early."
            )

    command_to_class = {command: index for index, command in enumerate(commands)}
    marker_to_class = {
        marker: command_to_class[command]
        for marker, command in code_to_command.items()
    }
    labels = np.asarray(
        [marker_to_class[int(marker)] for marker in epochs.labels], dtype=np.int64
    )

    observed_classes, class_counts = np.unique(labels, return_counts=True)
    if observed_classes.size != len(commands):
        missing = [
            commands[index]
            for index in range(len(commands))
            if index not in set(observed_classes.tolist())
        ]
        raise ValueError("The XDF is missing silent trials for: " + ", ".join(missing))

    expected_per_command = metadata.get("trials_per_command")
    if session_status == "completed" and expected_per_command is not None:
        expected_count = int(expected_per_command)
        count_by_class = {
            int(class_index): int(count)
            for class_index, count in zip(observed_classes, class_counts)
        }
        wrong_counts = [
            f"{command}={count_by_class.get(index, 0)}"
            for index, command in enumerate(commands)
            if count_by_class.get(index, 0) != expected_count
        ]
        if wrong_counts:
            raise ValueError(
                f"Completed session must contain {expected_count} trials per "
                "command; observed " + ", ".join(wrong_counts) + "."
            )

    groups: Optional[np.ndarray] = None
    group_reason = "grouped CV disabled by configuration"
    if grouped_cv:
        groups, group_reason = _complete_block_groups(
            epochs.trial_indices, trial_sequence, commands
        )
        if groups is None:
            raise ValueError(
                "Grouped CV was requested but valid acquisition-block groups "
                f"could not be constructed: {group_reason}."
            )

    folds_used = min(int(cv_folds), int(class_counts.min()))
    if groups is not None:
        folds_used = min(folds_used, int(np.unique(groups).size))
    if folds_used < 2:
        raise ValueError("Not enough trials or acquisition blocks for cross-validation.")
    if folds_used != cv_folds:
        print(f"[Warning] Reducing CV folds from {cv_folds} to {folds_used}.")

    print(
        f"Epochs: {epochs.data.shape}; rejected boundary trials: {len(epochs.rejected)}"
    )
    print(
        f"Cross-validation: {folds_used} folds; "
        + (group_reason if groups is not None else "stratified random folds")
    )

    classifiers = build_classifiers(
        random_state=random_state,
        model_names=model_names,
    )
    if "RidgeClassifier" not in classifiers:
        raise RuntimeError(
            "RidgeClassifier is required for the fixed OPM-matched analysis."
        )

    # The same trial partitions are reused for every feature family so the
    # secondary feature comparisons differ only in representation.
    split_stub = np.zeros((labels.size, 1), dtype=float)
    cv_splits = make_cv_splits(
        split_stub,
        labels,
        n_splits=folds_used,
        random_state=random_state,
        groups=groups,
    )

    feature_results: Dict[str, Any] = {}
    best_overall: Optional[Dict[str, Any]] = None

    if not verbose_features:
        print(
            f"Evaluating {len(feature_names)} feature families with "
            f"{len(classifiers)} OPM-compatible classifiers..."
        )

    for feature_index, feature_name in enumerate(feature_names, start=1):
        if verbose_features:
            print(f"\nExtracting {feature_name} features...")
        else:
            print(
                f"\rFeature progress: {feature_index}/{len(feature_names)}",
                end="",
                flush=True,
            )
        feature_matrix = extract_feature_matrix(
            epochs.data,
            feature_name,
            preprocessing.sampling_rate,
            low_frequency=feature_low_frequency,
            high_frequency=feature_high_frequency,
        )
        if verbose_features:
            print(f"Feature matrix: {feature_matrix.shape}")
        summaries, confusion_matrices = run_classifiers(
            feature_matrix,
            labels,
            groups=groups,
            n_splits=folds_used,
            random_state=random_state,
            classifiers=classifiers,
            splits=cv_splits,
        )

        best_model = next(iter(summaries))
        best_metrics = summaries[best_model]
        feature_results[feature_name] = {
            "matrix_shape": tuple(int(value) for value in feature_matrix.shape),
            "frequency_range_hz": (
                feature_low_frequency,
                feature_high_frequency,
            ),
            "summary": summaries,
            "confusion_matrices": confusion_matrices,
            "best_model": best_model,
        }

        candidate = {
            "feature": feature_name,
            "model": best_model,
            **best_metrics,
        }
        if (
            best_overall is None
            or candidate["Accuracy"] > best_overall["Accuracy"]
        ):
            best_overall = candidate
        if verbose_features:
            print(
                f"Best {feature_name}: {best_model} | "
                f"accuracy={best_metrics['Accuracy']:.4f} | "
                f"macro F1={best_metrics['Macro F1']:.4f}"
            )

    if not verbose_features:
        print()

    covariance_results = feature_results["covar"]["summary"]
    covariance_best_model = next(iter(covariance_results))
    covariance_best = {
        "feature": "covar",
        "model": covariance_best_model,
        **covariance_results[covariance_best_model],
    }

    primary_metrics = covariance_results.get("RidgeClassifier")
    if primary_metrics is None:
        raise RuntimeError(
            "RidgeClassifier did not complete all folds for covariance features."
        )
    primary_matched = {
        "feature": "covar",
        "model": "RidgeClassifier",
        **primary_metrics,
    }

    ridge_best: Optional[Dict[str, Any]] = None
    for feature_name, feature_data in feature_results.items():
        ridge_metrics = feature_data["summary"].get("RidgeClassifier")
        if ridge_metrics is None:
            continue
        candidate = {
            "feature": feature_name,
            "model": "RidgeClassifier",
            **ridge_metrics,
        }
        if ridge_best is None or candidate["Accuracy"] > ridge_best["Accuracy"]:
            ridge_best = candidate
    if ridge_best is None or best_overall is None:
        raise RuntimeError("Could not construct the ExG sensitivity results.")

    sensitivity_analysis = {
        "covariance_best_classifier": covariance_best,
        "ridge_best_feature": ridge_best,
        "best_feature_classifier": best_overall,
    }

    chance_level = 1.0 / len(commands)
    output_path = Path(results_save_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() != ".pkl":
        output_path = output_path.with_suffix(".pkl")
    summary_path = output_path.with_name(output_path.stem + "_summary.json")

    results: Dict[str, Any] = {
        "analysis": {
            "pipeline": "OPM-matched silent facial-ExG classical decoding",
            "xdf_path": str(xdf_path),
            "metadata_path": str(Path(metadata_path).expanduser().resolve()),
            "silent_only": True,
            "exg_only": True,
            "lsl_stream_type": "EEG",
            "expected_sampling_rate_hz": float(expected_sampling_rate),
            "detected_sampling_rate_hz": detected_sampling_rate,
            "feature_low_frequency_hz": feature_low_frequency,
            "feature_high_frequency_hz": feature_high_frequency,
            "epoch_tmin_seconds": float(epoch_tmin),
            "epoch_tmax_seconds": requested_tmax,
            "cv_folds_requested": int(cv_folds),
            "cv_folds_used": int(folds_used),
            "grouped_cv_requested": bool(grouped_cv),
            "grouped_cv_used": groups is not None,
            "cv_grouping": group_reason if groups is not None else "stratified random folds",
            "random_state": int(random_state),
            "chance_level": chance_level,
            "selection_metric": "Accuracy",
            "primary_feature": "covar",
            "primary_classifier": "RidgeClassifier",
            "classifiers_discovered": list(classifiers),
            "software_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
            },
        },
        "session_metadata": metadata,
        "stream": {
            "exg": {
                key: value
                for key, value in session_data["eeg"].items()
                if key not in {"data", "ts"}
            },
            "markers": {
                key: value
                for key, value in session_data["markers"].items()
                if key not in {"data", "ts"}
            },
        },
        "preprocessing": preprocessing.report,
        "epoching": {
            "shape": tuple(int(value) for value in epochs.data.shape),
            "accepted_trials": int(epochs.data.shape[0]),
            "recorded_silent_markers": recorded_target_events,
            "rejected_trials": list(epochs.rejected),
            "trial_indices": epochs.trial_indices,
            "marker_codes": epochs.labels,
            "onsets": epochs.onsets,
        },
        "classes": {
            "commands": commands,
            "marker_to_command": code_to_command,
            "counts": {
                commands[int(class_index)]: int(count)
                for class_index, count in zip(observed_classes, class_counts)
            },
        },
        "features": feature_results,
        "primary_matched": primary_matched,
        "sensitivity_analysis": sensitivity_analysis,
        "best_overall": best_overall,
        "outputs": {
            "pickle_path": str(output_path),
            "json_summary_path": str(summary_path),
        },
    }

    _atomic_pickle_dump(results, output_path)
    _atomic_json_dump(_build_compact_json_summary(results), summary_path)

    if print_final_summary:
        print("\nFinal silent facial ExG-headphone result")
        print(f"Chance level: {chance_level:.4f}")
        print(
            "Primary OPM-matched: covar + RidgeClassifier | "
            f"accuracy={primary_matched['Accuracy']:.4f}"
        )
        print(
            "Secondary ExG sensitivity: "
            f"{best_overall['feature']} + {best_overall['model']} | "
            f"accuracy={best_overall['Accuracy']:.4f}"
        )
        print(f"Saved full results: {output_path}")
        print(f"Saved JSON summary: {summary_path}")
    return results
