"""Nested user-dependent optimization of a Ridge classifier for silent speech.

This script replaces the previous tune-then-cross-validate workflow with true
nested cross-validation:

* The outer eight-fold split is used only for performance estimation.
* All preprocessing, feature selection, and hyperparameter tuning are fitted
  using the corresponding outer-training data.
* The outer-test data are predicted exactly once and are never used for model
  selection.
* A final model may optionally be tuned on all trials after evaluation. That
  model is saved for later use but is not used to calculate reported accuracy.

The script expects ``get_data.py``, ``dsp_module.py``, and
``feature_extraction.py`` to be importable from the project directory.
"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import (
    GridSearchCV,
    HalvingGridSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_extraction import extract_features
from get_data import do_preprocessing, epoch_data, load_data


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = Path("OPM_data_commands")
RESULTS_FILE = Path("derivatives/silent_user_dependent_ridge_nested_cv.pkl")

CALIBRATION_FACTOR = 0.0027
EXPECTED_FS = 2_000.0
CUTOFF = (1.0, 50.0)
EPOCH_DURATION = 1.5
FEATURE_TYPE = "covar"

OUTER_FOLDS = 8
INNER_FOLDS = 4
RANDOM_STATE = 42
N_JOBS = -1
SEARCH_VERBOSE = 0

# Nested-CV performance does not require a final all-trial model. Enable this
# only when an estimator for later deployment is explicitly needed.
FIT_FINAL_MODEL = False


# ---------------------------------------------------------------------------
# Fractional univariate feature selector
# ---------------------------------------------------------------------------

class FractionalSelectKBest(BaseEstimator, TransformerMixin):
    """Select a fraction of the available features using an ANOVA F-score.

    ``sklearn.feature_selection.SelectKBest`` accepts an integer ``k`` or
    ``"all"``; it does not accept proportions such as 0.2. This wrapper makes
    the intended 20%, 50%, and 80% search values valid while retaining the
    selector inside the cross-validation pipeline.
    """

    def __init__(self, fraction: float | str = "all", score_func=f_classif):
        self.fraction = fraction
        self.score_func = score_func

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FractionalSelectKBest":
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"Expected a 2-D feature matrix, received {X.shape}.")

        self.n_features_in_ = X.shape[1]
        if self.n_features_in_ == 0:
            raise ValueError("No features remain before univariate selection.")

        if self.fraction == "all":
            k: int | str = "all"
        else:
            fraction = float(self.fraction)
            if not 0.0 < fraction <= 1.0:
                raise ValueError(
                    "fraction must be in (0, 1] or equal to 'all'; "
                    f"received {self.fraction!r}."
                )
            k = max(1, int(np.ceil(fraction * self.n_features_in_)))

        self.k_ = k
        self.selector_ = SelectKBest(score_func=self.score_func, k=k)
        self.selector_.fit(X, y)
        self.scores_ = self.selector_.scores_
        self.pvalues_ = self.selector_.pvalues_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.selector_.transform(X)

    def get_support(self, indices: bool = False) -> np.ndarray:
        return self.selector_.get_support(indices=indices)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return self.selector_.get_feature_names_out(input_features)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def _single_sampling_rate(fs: Any, expected_fs: float = EXPECTED_FS) -> float:
    """Return one validated sampling rate from scalar or array-like input."""

    fs_values = np.asarray(fs, dtype=float).reshape(-1)
    if fs_values.size == 0 or not np.all(np.isfinite(fs_values)):
        raise ValueError("The loaded sampling rate is empty or non-finite.")
    if not np.allclose(fs_values, fs_values[0]):
        raise ValueError(f"Inconsistent sampling rates were loaded: {fs_values}.")

    fs_value = float(fs_values[0])
    if not np.isclose(fs_value, expected_fs):
        raise ValueError(
            f"Expected a sampling rate of {expected_fs:g} Hz, got {fs_value:g} Hz."
        )
    return fs_value


def remove_fixation_and_balance(
    trials: np.ndarray,
    labels: np.ndarray,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove fixation trials and balance classes reproducibly.

    Balancing is performed only when class counts differ. Sampling is without
    replacement and uses an explicit random seed.
    """

    trials = np.asarray(trials)
    labels = np.asarray(labels)
    if trials.shape[0] != labels.shape[0]:
        raise ValueError("The number of trials and labels does not match.")

    keep = labels != "+"
    trials = trials[keep]
    labels = labels[keep]

    classes, counts = np.unique(labels, return_counts=True)
    if classes.size < 2:
        raise ValueError("At least two non-fixation classes are required.")

    if np.all(counts == counts[0]):
        return trials, labels

    rng = np.random.default_rng(random_state)
    target_count = int(counts.min())
    selected = []
    for class_label in classes:
        class_indices = np.flatnonzero(labels == class_label)
        selected.append(rng.choice(class_indices, target_count, replace=False))

    selected_indices = np.concatenate(selected)
    rng.shuffle(selected_indices)
    return trials[selected_indices], labels[selected_indices]


def prepare_subject_features(
    subject_dir: Path,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load, preprocess, epoch, balance, and featurize one participant."""

    data, fs, start, time_stamps, labels = load_data(str(subject_dir))
    fs_value = _single_sampling_rate(fs)

    start_values = np.asarray(start, dtype=float).reshape(-1)
    if start_values.size == 0:
        raise ValueError(f"No start time was loaded for {subject_dir.name}.")

    data = np.asarray(data, dtype=float) / CALIBRATION_FACTOR
    time_stamps = np.asarray(time_stamps, dtype=float)
    if data.ndim != 2:
        raise ValueError(
            f"Expected continuous data shaped [channels, time], got {data.shape}."
        )

    # Filtering is performed on continuous data before epoching.
    data = do_preprocessing(data, fs_value, CUTOFF, "bandpass")
    relative_timestamps = time_stamps - float(start_values[0])

    trials, trial_labels = epoch_data(
        data,
        fs_value,
        labels,
        relative_timestamps,
        EPOCH_DURATION,
    )
    trials, trial_labels = remove_fixation_and_balance(
        trials,
        trial_labels,
        random_state=random_state,
    )

    X = np.asarray(
        [
            extract_features(np.asarray(trial, dtype=float), FEATURE_TYPE)
            for trial in trials
        ],
        dtype=float,
    )
    y = np.asarray(trial_labels)

    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(
            f"Invalid feature/label shapes for {subject_dir.name}: "
            f"X={X.shape}, y={y.shape}."
        )
    if not np.all(np.isfinite(X)):
        bad_count = int(np.size(X) - np.isfinite(X).sum())
        raise ValueError(
            f"Feature extraction produced {bad_count} non-finite values for "
            f"{subject_dir.name}."
        )

    _, class_counts = np.unique(y, return_counts=True)
    if class_counts.min() < OUTER_FOLDS:
        raise ValueError(
            f"Each class requires at least {OUTER_FOLDS} trials for outer CV; "
            f"the minimum for {subject_dir.name} is {class_counts.min()}."
        )

    return X, y


# ---------------------------------------------------------------------------
# Model and search spaces
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    """Construct the leakage-safe preprocessing and Ridge pipeline."""

    return Pipeline(
        steps=[
            ("variance", VarianceThreshold(threshold=0.1)),
            ("scaler", StandardScaler()),
            ("feature_select", FractionalSelectKBest(score_func=f_classif)),
            (
                "ridge",
                RidgeClassifier(
                    max_iter=1_000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def stage_one_grid() -> dict[str, list[Any]]:
    """Broad search used inside each outer-training fold."""

    return {
        "feature_select__fraction": [0.2, 0.5, 0.8, "all"],
        "ridge__alpha": np.logspace(-6, 6, 7).tolist(),
        "ridge__solver": ["auto", "svd", "lsqr", "saga", "sparse_cg"],
        "ridge__tol": [1e-4],
        "ridge__fit_intercept": [True],
        "ridge__positive": [False],
    }


def _refined_fractions(best_fraction: float | str) -> list[float | str]:
    if best_fraction == "all":
        return [0.7, 0.85, "all"]

    center = float(best_fraction)
    candidates = np.clip(
        center * np.array([0.7, 0.9, 1.0, 1.1, 1.3]),
        0.05,
        1.0,
    )
    output: list[float | str] = []
    for value in np.unique(np.round(candidates, 4)):
        candidate: float | str = "all" if np.isclose(value, 1.0) else float(value)
        if candidate not in output:
            output.append(candidate)
    return output


def stage_two_grid(stage_one_best: dict[str, Any]) -> list[dict[str, list[Any]]]:
    """Refine the broad-search result using valid conditional solver grids."""

    best_alpha = float(stage_one_best["ridge__alpha"])
    alpha_values = np.logspace(
        np.log10(best_alpha / 3.0),
        np.log10(best_alpha * 3.0),
        5,
    ).tolist()

    common_grid: dict[str, list[Any]] = {
        "feature_select__fraction": _refined_fractions(
            stage_one_best["feature_select__fraction"]
        ),
        "ridge__alpha": alpha_values,
        "ridge__tol": [1e-5, 1e-4, 1e-3, 1e-2],
        "ridge__fit_intercept": [True, False],
        "ridge__max_iter": [1_000],
    }

    # Positive coefficients are supported only with the lbfgs solver. Keeping
    # the spaces conditional prevents incompatible candidates from silently
    # failing during the search.
    return [
        {
            **common_grid,
            "ridge__solver": [stage_one_best["ridge__solver"]],
            "ridge__positive": [False],
        },
        {
            **common_grid,
            "ridge__solver": ["lbfgs"],
            "ridge__positive": [True],
        },
    ]


def two_stage_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> tuple[HalvingGridSearchCV, GridSearchCV]:
    """Run both tuning stages using only one outer-training partition."""

    inner_cv = StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=random_state,
    )

    stage_one = HalvingGridSearchCV(
        estimator=build_pipeline(),
        param_grid=stage_one_grid(),
        scoring="accuracy",
        cv=inner_cv,
        factor=3,
        refit=True,
        n_jobs=N_JOBS,
        verbose=SEARCH_VERBOSE,
        error_score="raise",
    )
    stage_one.fit(X_train, y_train)

    stage_two = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=stage_two_grid(stage_one.best_params_),
        scoring="accuracy",
        cv=inner_cv,
        refit=True,
        n_jobs=N_JOBS,
        verbose=SEARCH_VERBOSE,
        error_score="raise",
        return_train_score=False,
    )
    stage_two.fit(X_train, y_train)
    return stage_one, stage_two


# ---------------------------------------------------------------------------
# Nested evaluation
# ---------------------------------------------------------------------------

def normalized_confusion_matrix(cm: np.ndarray) -> np.ndarray:
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )


def nested_evaluate_subject(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int,
) -> dict[str, Any]:
    """Return unbiased outer-fold predictions and tuning diagnostics."""

    class_labels = np.unique(y)
    outer_cv = StratifiedKFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=random_state,
    )

    out_of_fold_predictions = np.empty_like(y)
    assigned = np.zeros(y.shape[0], dtype=bool)
    fold_results: list[dict[str, Any]] = []

    for fold_index, (train_indices, test_indices) in enumerate(
        outer_cv.split(X, y),
        start=1,
    ):
        print(f"    Outer fold {fold_index}/{OUTER_FOLDS}")
        stage_one, stage_two = two_stage_search(
            X[train_indices],
            y[train_indices],
            random_state=random_state + fold_index,
        )

        predictions = stage_two.best_estimator_.predict(X[test_indices])
        out_of_fold_predictions[test_indices] = predictions
        assigned[test_indices] = True

        fitted_variance = stage_two.best_estimator_.named_steps["variance"]
        fitted_selector = stage_two.best_estimator_.named_steps["feature_select"]
        variance_support = fitted_variance.get_support(indices=True)
        selected_after_variance = fitted_selector.get_support(indices=True)
        selected_original_features = variance_support[selected_after_variance]

        fold_accuracy = accuracy_score(y[test_indices], predictions)
        fold_cm = confusion_matrix(
            y[test_indices],
            predictions,
            labels=class_labels,
        )
        fold_results.append(
            {
                "fold": fold_index,
                "train_indices": train_indices,
                "test_indices": test_indices,
                "accuracy": float(fold_accuracy),
                "confusion_matrix": fold_cm,
                "stage_one_best_score": float(stage_one.best_score_),
                "stage_one_best_params": stage_one.best_params_,
                "stage_two_best_score": float(stage_two.best_score_),
                "stage_two_best_params": stage_two.best_params_,
                "anova_scores_after_variance_filter": fitted_selector.scores_,
                "selected_original_feature_indices": selected_original_features,
            }
        )
        print(
            f"      accuracy={fold_accuracy:.4f}; "
            f"inner best={stage_two.best_score_:.4f}"
        )

    if not assigned.all():
        missing = np.flatnonzero(~assigned)
        raise RuntimeError(f"Outer CV did not predict trial indices {missing.tolist()}.")

    participant_accuracy = accuracy_score(y, out_of_fold_predictions)
    participant_cm = confusion_matrix(y, out_of_fold_predictions, labels=class_labels)
    fold_accuracies = np.asarray(
        [fold["accuracy"] for fold in fold_results],
        dtype=float,
    )

    return {
        "accuracy": float(participant_accuracy),
        "outer_fold_accuracies": fold_accuracies,
        "outer_fold_accuracy_mean": float(fold_accuracies.mean()),
        "outer_fold_accuracy_sd": float(fold_accuracies.std(ddof=0)),
        "class_labels": class_labels,
        "y_true": y.copy(),
        "y_pred": out_of_fold_predictions,
        "confusion_matrix": participant_cm,
        "normalized_confusion_matrix": normalized_confusion_matrix(participant_cm),
        "fold_results": fold_results,
    }


def fit_final_subject_model(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int,
) -> dict[str, Any]:
    """Tune a deployment model on all trials after performance estimation."""

    stage_one, stage_two = two_stage_search(X, y, random_state=random_state)
    return {
        "model": stage_two.best_estimator_,
        "stage_one_best_score": float(stage_one.best_score_),
        "stage_one_best_params": stage_one.best_params_,
        "stage_two_best_score": float(stage_two.best_score_),
        "stage_two_best_params": stage_two.best_params_,
        "note": (
            "This model was fitted after nested evaluation using all available "
            "participant trials. It was not used to calculate reported accuracy."
        ),
    }


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def subject_directories(data_dir: Path) -> list[Path]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir.resolve()}")

    directories = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if not directories:
        raise FileNotFoundError(f"No participant directories found in {data_dir.resolve()}.")
    return directories


def run_analysis() -> dict[str, Any]:
    np.random.seed(RANDOM_STATE)
    subjects = subject_directories(DATA_DIR)
    results: dict[str, Any] = {
        "analysis": "user-dependent Ridge classifier with true nested CV",
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "random_state": RANDOM_STATE,
        "cutoff_hz": CUTOFF,
        "calibration_factor": CALIBRATION_FACTOR,
        "epoch_duration_s": EPOCH_DURATION,
        "feature_type": FEATURE_TYPE,
        "performance_source": (
            "Outer-fold predictions only; all preprocessing and tuning were "
            "restricted to each outer-training partition."
        ),
        "subjects": {},
    }

    print(f"Found {len(subjects)} participant directories.")
    total_start = time.perf_counter()

    for subject_index, subject_dir in enumerate(subjects, start=1):
        participant_start = time.perf_counter()
        participant_seed = RANDOM_STATE + subject_index * 100
        print(f"\n[{subject_index}/{len(subjects)}] {subject_dir.name}")

        X, y = prepare_subject_features(
            subject_dir,
            random_state=participant_seed,
        )
        classes, counts = np.unique(y, return_counts=True)
        print(
            f"  trials={X.shape[0]}, features={X.shape[1]}, "
            f"classes={classes.size}, counts={counts.tolist()}"
        )

        participant_result = nested_evaluate_subject(
            X,
            y,
            random_state=participant_seed,
        )
        participant_result.update(
            {
                "n_trials": int(X.shape[0]),
                "n_features": int(X.shape[1]),
                "class_counts": dict(zip(classes.tolist(), counts.tolist())),
            }
        )

        if FIT_FINAL_MODEL:
            print("    Fitting final all-trial model (not used for accuracy) ...")
            participant_result["final_model"] = fit_final_subject_model(
                X,
                y,
                random_state=participant_seed + 10_000,
            )

        participant_result["runtime_seconds"] = float(
            time.perf_counter() - participant_start
        )
        results["subjects"][subject_dir.name] = participant_result
        print(
            f"  nested-CV accuracy={participant_result['accuracy']:.4f}; "
            f"runtime={participant_result['runtime_seconds'] / 60:.1f} min"
        )

    participant_accuracies = np.asarray(
        [entry["accuracy"] for entry in results["subjects"].values()],
        dtype=float,
    )
    results["participant_accuracies"] = participant_accuracies
    results["group_mean_accuracy"] = float(participant_accuracies.mean())
    results["group_sd_population"] = float(participant_accuracies.std(ddof=0))
    results["group_sd_sample"] = (
        float(participant_accuracies.std(ddof=1))
        if participant_accuracies.size > 1
        else float("nan")
    )

    subject_entries = list(results["subjects"].values())
    reference_labels = subject_entries[0]["class_labels"]
    if all(
        np.array_equal(entry["class_labels"], reference_labels)
        for entry in subject_entries
    ):
        group_cm = np.sum(
            [entry["confusion_matrix"] for entry in subject_entries],
            axis=0,
        )
        results["group_class_labels"] = reference_labels
        results["group_confusion_matrix"] = group_cm
        results["group_normalized_confusion_matrix"] = normalized_confusion_matrix(
            group_cm
        )
    results["total_runtime_seconds"] = float(time.perf_counter() - total_start)

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_FILE.open("wb") as file_handle:
        pickle.dump(results, file_handle, protocol=pickle.HIGHEST_PROTOCOL)

    print("\nNested evaluation complete")
    print(f"Participant accuracies: {np.round(participant_accuracies, 4).tolist()}")
    print(
        "Group accuracy: "
        f"{results['group_mean_accuracy'] * 100:.2f}% ± "
        f"{results['group_sd_population'] * 100:.2f}% "
        "(population SD across participants)"
    )
    print(f"Saved: {RESULTS_FILE.resolve()}")
    return results


if __name__ == "__main__":
    # On Windows, this guard is required when GridSearchCV uses multiprocessing.
    run_analysis()
