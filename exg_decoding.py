"""OPM-matched classical decoding for the silent ExG headphone.

The primary analysis intentionally mirrors the OPM user-dependent analysis:
eight-fold shuffled stratified cross-validation, fold-wise StandardScaler,
the same sklearn classifier discovery/exclusion rules, and accuracy-based
model ranking. Acquisition-block grouping remains available only as an
explicit sensitivity option.
"""

from __future__ import annotations

import time
import warnings
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.linear_model import (
    LogisticRegression,
    LogisticRegressionCV,
    PassiveAggressiveClassifier,
    Perceptron,
    RidgeClassifier,
    RidgeClassifierCV,
    SGDClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, NuSVC, SVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier


# Explicitly listing the OPM classifier set is more reproducible than calling
# sklearn.utils.all_estimators().  In scikit-learn 1.8, all_estimators crawls
# sklearn.externals.array_api_compat.torch and can therefore import a broken or
# otherwise irrelevant PyTorch installation on Windows.
OPM_CLASSIFIER_CLASSES = (
    AdaBoostClassifier,
    BaggingClassifier,
    BernoulliNB,
    CalibratedClassifierCV,
    DecisionTreeClassifier,
    ExtraTreeClassifier,
    ExtraTreesClassifier,
    GaussianNB,
    GaussianProcessClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    KNeighborsClassifier,
    LinearDiscriminantAnalysis,
    LinearSVC,
    LogisticRegression,
    LogisticRegressionCV,
    MLPClassifier,
    NearestCentroid,
    NuSVC,
    PassiveAggressiveClassifier,
    Perceptron,
    RandomForestClassifier,
    RidgeClassifier,
    RidgeClassifierCV,
    SGDClassifier,
    SVC,
)


def build_classifiers(
    *,
    random_state: int = 42,
    model_names: Optional[Sequence[str]] = None,
) -> Dict[str, ClassifierMixin]:
    """Instantiate the OPM-compatible sklearn classifier set.

    The exact discovered list is saved with every result because sklearn can
    add or deprecate estimators across versions. Setting estimator seeds does
    not alter deterministic models such as RidgeClassifier, but makes the
    secondary sensitivity analysis reproducible.
    """
    requested = (
        None
        if model_names is None
        else {str(name).strip() for name in model_names if str(name).strip()}
    )
    if model_names is not None and not requested:
        raise ValueError("model_names cannot be empty when provided.")

    classifiers: Dict[str, ClassifierMixin] = {}
    for classifier_class in OPM_CLASSIFIER_CLASSES:
        name = classifier_class.__name__
        if requested is not None and name not in requested:
            continue

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator = classifier_class()
            parameters = estimator.get_params(deep=False)

            updates: Dict[str, object] = {}
            if "max_iter" in parameters:
                updates["max_iter"] = 1000
            if name == "LinearSVC" and "max_iter" in parameters:
                updates["max_iter"] = 10_000
            if "random_state" in parameters:
                updates["random_state"] = int(random_state)
            if updates:
                estimator.set_params(**updates)
            classifiers[name] = estimator
        except Exception as exc:
            raise RuntimeError(
                f"Could not instantiate required classifier {name}: {exc}"
            ) from exc

    if requested is not None:
        missing = sorted(requested - set(classifiers))
        if missing:
            raise ValueError(
                "Requested classifiers were unavailable: " + ", ".join(missing)
            )
    if not classifiers:
        raise RuntimeError("No compatible sklearn classifiers were discovered.")
    return classifiers


def _validate_inputs(
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    n_splits: int,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    features = np.asarray(X, dtype=np.float64)
    labels = np.asarray(y).reshape(-1)
    group_values = None if groups is None else np.asarray(groups).reshape(-1)

    if features.ndim != 2:
        raise ValueError("X must have shape (trials, features).")
    if features.shape[0] != labels.size:
        raise ValueError("X and y contain different numbers of trials.")
    if features.shape[1] < 1 or features.shape[0] < 2:
        raise ValueError(f"Feature matrix is too small: {features.shape}.")
    if not np.isfinite(features).all():
        raise ValueError("X contains NaN or infinite values.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    class_labels, class_counts = np.unique(labels, return_counts=True)
    if class_labels.size < 2:
        raise ValueError("At least two command classes are required.")
    if class_counts.min() < n_splits:
        raise ValueError(
            f"The smallest class has {class_counts.min()} trials, fewer than "
            f"n_splits={n_splits}."
        )
    if group_values is not None:
        if group_values.size != labels.size:
            raise ValueError("groups must contain one value per trial.")
        if np.unique(group_values).size < n_splits:
            raise ValueError("There are fewer acquisition blocks than CV folds.")
    return features, labels, group_values, class_labels


def make_cv_splits(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int = 8,
    random_state: int = 42,
    groups: Optional[np.ndarray] = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create one shared set of folds for every feature and classifier."""
    features, labels, group_values, _ = _validate_inputs(
        X, y, groups, n_splits
    )
    if group_values is None:
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )
        return list(splitter.split(features, labels))

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    return list(splitter.split(features, labels, group_values))


def _fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Macro F1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "Weighted F1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "Cohen Kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def _evaluate_classifier(
    estimator: ClassifierMixin,
    X: np.ndarray,
    y: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    class_labels: np.ndarray,
) -> tuple[Dict[str, float], np.ndarray]:
    """Evaluate one classifier; any failed fold invalidates the classifier."""
    metrics_by_fold: Dict[str, list[float]] = {
        "Accuracy": [],
        "Balanced Accuracy": [],
        "Macro F1": [],
        "Weighted F1": [],
        "Cohen Kappa": [],
    }
    out_of_fold = np.empty(y.size, dtype=y.dtype)
    predicted_mask = np.zeros(y.size, dtype=bool)
    start = time.perf_counter()

    for train_indices, test_indices in splits:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_indices])
        X_test = scaler.transform(X[test_indices])

        model = clone(estimator)
        model.fit(X_train, y[train_indices])
        predictions = np.asarray(model.predict(X_test)).astype(y.dtype, copy=False)
        if predictions.size != test_indices.size:
            raise ValueError(
                f"Expected {test_indices.size} predictions, received "
                f"{predictions.size}."
            )

        out_of_fold[test_indices] = predictions
        predicted_mask[test_indices] = True
        fold_metrics = _fold_metrics(y[test_indices], predictions)
        for metric, value in fold_metrics.items():
            metrics_by_fold[metric].append(value)

    if not predicted_mask.all():
        raise RuntimeError("Classifier did not produce complete out-of-fold predictions.")

    summary: Dict[str, float] = {}
    for metric, values in metrics_by_fold.items():
        array = np.asarray(values, dtype=float)
        summary[metric] = float(np.mean(array))
        # ddof=0 matches the original OPM participant-level CV code.
        summary[f"{metric} SD"] = float(np.std(array, ddof=0))
    summary["F1 Score"] = summary["Macro F1"]
    summary["F1 Score SD"] = summary["Macro F1 SD"]
    summary["Time Taken"] = float(time.perf_counter() - start)
    summary["Successful Folds"] = float(len(splits))
    summary["Failed Folds"] = 0.0
    summary["Prediction Coverage"] = 1.0

    matrix = confusion_matrix(y, out_of_fold, labels=class_labels)
    return summary, matrix


def run_classifiers(
    X: np.ndarray,
    y: np.ndarray,
    *,
    groups: Optional[np.ndarray] = None,
    n_splits: int = 8,
    random_state: int = 42,
    model_names: Optional[Sequence[str]] = None,
    classifiers: Optional[Mapping[str, ClassifierMixin]] = None,
    splits: Optional[Sequence[tuple[np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    """Evaluate OPM-compatible classifiers and rank them by accuracy."""
    features, labels, group_values, class_labels = _validate_inputs(
        X, y, groups, n_splits
    )
    if splits is None:
        split_list = make_cv_splits(
            features,
            labels,
            n_splits=n_splits,
            random_state=random_state,
            groups=group_values,
        )
    else:
        split_list = list(splits)
        if len(split_list) != n_splits:
            raise ValueError(
                f"Expected {n_splits} CV splits, received {len(split_list)}."
            )

    estimator_map = (
        dict(classifiers)
        if classifiers is not None
        else build_classifiers(random_state=random_state, model_names=model_names)
    )
    if model_names is not None and classifiers is not None:
        requested = {str(name).strip() for name in model_names}
        estimator_map = {
            name: estimator
            for name, estimator in estimator_map.items()
            if name in requested
        }
    if not estimator_map:
        raise ValueError("No classifiers remain for evaluation.")

    summaries: Dict[str, Dict[str, float]] = {}
    confusion_matrices: Dict[str, np.ndarray] = {}
    failures: list[str] = []

    for model_name, estimator in estimator_map.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                summary, matrix = _evaluate_classifier(
                    estimator,
                    features,
                    labels,
                    split_list,
                    class_labels,
                )
            summaries[model_name] = summary
            confusion_matrices[model_name] = matrix
        except Exception as exc:
            failures.append(f"{model_name}: {type(exc).__name__}: {exc}")

    if failures:
        warnings.warn(
            "Classifiers excluded because at least one CV fold failed:\n  - "
            + "\n  - ".join(failures),
            RuntimeWarning,
        )
    if not summaries:
        raise RuntimeError("Every classifier failed the complete CV analysis.")

    # criterion. Secondary metrics are retained as deterministic tie breakers.
    summaries = dict(
        sorted(
            summaries.items(),
            key=lambda item: (
                item[1].get("Accuracy", -np.inf),
                item[1].get("Balanced Accuracy", -np.inf),
                item[1].get("Macro F1", -np.inf),
            ),
            reverse=True,
        )
    )
    return summaries, confusion_matrices


# Backward-compatible name used by earlier notebooks.
run_lazypredict = run_classifiers
