"""Plot group comparisons from saved ExG result PKL files.

This file can be run in either of two ways:

1. Spyder: place it beside ``main.py`` and click Run.
2. Terminal::

       python plot_exg_results.py

The default configuration analyses the 1-50 Hz result files in
``data/results`` and writes figures and CSV tables to
``data/results/figures/band-1-50Hz``.

The final panel sums the confusion matrix from each recording's saved
``best_overall`` feature-classifier pair. Because the best pair is selected
separately for every recording, that aggregate is exploratory rather than a
held-out estimate for one fixed model.
"""

from __future__ import annotations

import argparse
import math
import pickle
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:
    import seaborn as sns
except ImportError as exc:
    raise ImportError(
        "This plotting script requires seaborn. Install it with "
        "`pip install seaborn`."
    ) from exc


# =============================================================================
# SPYDER CONFIGURATION
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "derivatives" / "exg_results"

# Analyse one frequency condition at a time. Change this pattern when needed,
# for example to "*_band-1-240Hz_silent_exg_results.pkl".
RESULT_PATTERN = "*_band-1-50Hz_silent_exg_opm_matched_results.pkl"

# Supported values: "Balanced Accuracy", "Macro F1", and "Accuracy".
METRIC = "Balanced Accuracy"

# Models must have predictions from every requested fold. This prevents a model
# that succeeded on only some folds from appearing artificially competitive.
REQUIRE_COMPLETE_CV = True

# A feature-classifier cell must be available in this fraction of recordings to
# enter the across-session comparison. A value of 1.0 requires every session.
MIN_SESSION_FRACTION = 1.0

# None plots every eligible classifier. Set an integer such as 15 for a smaller
# heatmap containing only the highest-scoring classifiers.
TOP_CLASSIFIERS: Optional[int] = None

SHOW_FIGURES = True
FIGURE_DPI = 300


FEATURE_ORDER = [
    "rms",
    "mav",
    "logvar",
    "wl",
    "zcr",
    "ssc",
    "wamp",
    "tkeo",
    "envelope_burstiness",
    "envelope_hjorth",
    "bandpower",
    "mpf",
    "median_frequency",
    "spectral_entropy",
    "covar",
    "log_cov",
]

METRIC_ALIASES = {
    "balanced_accuracy": "Balanced Accuracy",
    "macro_f1": "Macro F1",
    "accuracy": "Accuracy",
    "Balanced Accuracy": "Balanced Accuracy",
    "Macro F1": "Macro F1",
    "Accuracy": "Accuracy",
}


def _metric_name(value: str) -> str:
    """Return the PKL metric key corresponding to a CLI/configuration value."""
    try:
        return METRIC_ALIASES[value]
    except KeyError as exc:
        choices = ", ".join(sorted(METRIC_ALIASES))
        raise ValueError(f"Unknown metric {value!r}. Choose from: {choices}.") from exc


def _metric_slug(metric: str) -> str:
    return metric.lower().replace(" ", "_")


def _short_recording_name(xdf_stem: str) -> str:
    """Create a compact but unique label such as P002/S001/run-001."""
    subject = re.search(r"sub-([^_]+)", xdf_stem, flags=re.IGNORECASE)
    session = re.search(r"ses-([^_]+)", xdf_stem, flags=re.IGNORECASE)
    run = re.search(r"run-([^_]+)", xdf_stem, flags=re.IGNORECASE)
    parts = []
    if subject:
        parts.append(subject.group(1))
    if session:
        parts.append(session.group(1))
    if run:
        parts.append(f"run-{run.group(1)}")
    return "/".join(parts) if parts else xdf_stem


def _recording_stem(results: Mapping[str, Any], pickle_path: Path) -> str:
    xdf_path = results.get("analysis", {}).get("xdf_path")
    if xdf_path:
        # Path handles Windows-style paths only when running on Windows, so
        # normalize separators before extracting the filename.
        return str(xdf_path).replace("\\", "/").rsplit("/", 1)[-1].removesuffix(
            ".xdf"
        )

    suffixes = (
        "_band-1-50Hz_silent_exg_results",
        "_silent_exg_results",
    )
    stem = pickle_path.stem
    for suffix in suffixes:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _band_label(results: Mapping[str, Any]) -> str:
    analysis = results.get("analysis", {})
    low = analysis.get("feature_low_frequency_hz")
    high = analysis.get("feature_high_frequency_hz")
    if low is None or high is None:
        return "unknown band"
    return f"{float(low):g}-{float(high):g} Hz"


def _load_result_rows(
    pickle_paths: Iterable[Path],
    metric: str,
    require_complete_cv: bool,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Convert all feature-classifier summaries to one long DataFrame."""
    rows: list[dict[str, Any]] = []
    recordings: list[dict[str, Any]] = []

    for pickle_path in pickle_paths:
        with pickle_path.open("rb") as handle:
            results = pickle.load(handle)

        if not isinstance(results, Mapping) or "features" not in results:
            print(f"[Skip] Unsupported result structure: {pickle_path.name}")
            continue

        analysis = results.get("analysis", {})
        requested_folds = int(
            analysis.get("cv_folds_used", analysis.get("cv_folds_requested", 0))
            or 0
        )
        chance = float(analysis.get("chance_level", np.nan))
        recording_id = _recording_stem(results, pickle_path)
        recording_label = _short_recording_name(recording_id)
        band = _band_label(results)

        recordings.append(
            {
                "recording_id": recording_id,
                "recording": recording_label,
                "band": band,
                "chance": chance,
                "pickle_path": str(pickle_path),
            }
        )

        for feature_name, feature_data in results["features"].items():
            summaries = feature_data.get("summary", {})
            for classifier_name, metrics in summaries.items():
                if metric not in metrics:
                    continue

                successful_folds = int(
                    round(float(metrics.get("Successful Folds", requested_folds)))
                )
                prediction_coverage = float(
                    metrics.get("Prediction Coverage", 1.0)
                )
                complete_cv = (
                    (requested_folds <= 0 or successful_folds == requested_folds)
                    and prediction_coverage >= 1.0 - 1e-12
                )
                if require_complete_cv and not complete_cv:
                    continue

                score = float(metrics[metric])
                if not np.isfinite(score):
                    continue

                row = {
                    "recording_id": recording_id,
                    "recording": recording_label,
                    "band": band,
                    "feature": str(feature_name),
                    "classifier": str(classifier_name),
                    "score": score,
                    "metric": metric,
                    "chance": chance,
                    "successful_folds": successful_folds,
                    "prediction_coverage": prediction_coverage,
                    "complete_cv": complete_cv,
                    "pickle_path": str(pickle_path),
                }
                for saved_metric in (
                    "Accuracy",
                    "Balanced Accuracy",
                    "Macro F1",
                    "Weighted F1",
                    "Cohen Kappa",
                ):
                    row[saved_metric] = float(metrics.get(saved_metric, np.nan))
                    row[f"{saved_metric} SD"] = float(
                        metrics.get(f"{saved_metric} SD", np.nan)
                    )
                rows.append(row)

    if not rows:
        raise RuntimeError(
            "No usable feature-classifier results were found. Check the result "
            "pattern, metric, and REQUIRE_COMPLETE_CV setting."
        )

    frame = pd.DataFrame(rows)
    unique_recordings = {
        item["recording_id"]: item for item in recordings
    }
    return frame, list(unique_recordings.values())


def _eligible_results(
    frame: pd.DataFrame,
    n_recordings: int,
    min_session_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Retain combinations represented in enough independent recordings."""
    if not 0 < min_session_fraction <= 1:
        raise ValueError("MIN_SESSION_FRACTION must be in the interval (0, 1].")

    minimum_count = max(1, math.ceil(n_recordings * min_session_fraction))
    counts = (
        frame.groupby(["feature", "classifier"])["recording_id"]
        .nunique()
        .rename("n_recordings")
        .reset_index()
    )
    eligible_pairs = counts.loc[counts["n_recordings"] >= minimum_count]
    eligible = frame.merge(
        eligible_pairs[["feature", "classifier"]],
        on=["feature", "classifier"],
        how="inner",
    )
    if eligible.empty:
        raise RuntimeError(
            "No feature-classifier combination met the minimum session "
            f"requirement ({minimum_count}/{n_recordings})."
        )
    return eligible, counts, minimum_count


def _ordered_features(values: Iterable[str]) -> list[str]:
    present = list(dict.fromkeys(str(value) for value in values))
    known = [feature for feature in FEATURE_ORDER if feature in present]
    unknown = sorted(set(present) - set(known))
    return known + unknown


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")


def _plot_heatmap(
    frame: pd.DataFrame,
    metric: str,
    chance: float,
    band: str,
    n_recordings: int,
    output_dir: Path,
    top_classifiers: Optional[int],
) -> pd.DataFrame:
    
    frame = frame.loc[frame["classifier"] != "QuadraticDiscriminantAnalysis"].copy()
    
    
    mean_matrix = frame.pivot_table(
        index="feature",
        columns="classifier",
        values="score",
        aggfunc="mean",
    )
    feature_order = _ordered_features(mean_matrix.index)
    mean_matrix = mean_matrix.reindex(feature_order)
    # Rows become classifiers; columns become features.
    mean_matrix = mean_matrix.T

    classifier_order = (
        mean_matrix.max(axis=0, skipna=True).sort_values(ascending=False).index
    )
    if top_classifiers is not None:
        if top_classifiers < 1:
            raise ValueError("TOP_CLASSIFIERS must be positive or None.")
        classifier_order = classifier_order[:top_classifiers]
    mean_matrix = mean_matrix.loc[:, classifier_order]

    percent_matrix = 100.0 * mean_matrix
    width = max(12.0, 0.62 * len(percent_matrix.columns) + 5.0)
    height = max(8.0, 0.46 * len(percent_matrix.index) + 3.0)
    fig, ax = plt.subplots(figsize=(width, height))

    finite_values = percent_matrix.to_numpy(dtype=float)
    vmax = float(np.nanmax(finite_values))
    vmin = 100.0 * chance if np.isfinite(chance) else float(np.nanmin(finite_values))
    if vmax <= vmin:
        vmin = float(np.nanmin(finite_values))

    annotate = percent_matrix.size <= 320
    sns.heatmap(
        percent_matrix,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        annot=annotate,
        fmt=".1f",
        linewidths=0.35,
        linecolor="white",
        cbar_kws={"label": f"Mean {metric} (%)"},
        ax=ax,
    )
    ax.set_title(
        "Feature-classifier Heatmap", 
        fontsize=30,
        fontweight="bold"
    )
    ax.set_xlabel("Features", fontsize=30, fontweight="bold")
    ax.set_ylabel("Classifiers", fontsize=30, fontweight="bold")

    ax.tick_params(axis="x", labelrotation=45)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")

    fig.tight_layout()
    _save_figure(fig, output_dir / "01_feature_classifier_heatmap.png")
    return mean_matrix


def _plot_raincloud_comparison(
    selected: pd.DataFrame,
    group_column: str,
    metric: str,
    chance: float,
    title: str,
    output_path: Path,
    max_groups: Optional[int] = None,
) -> pd.DataFrame:
    """Plot half violins, box plots, session points, and mean stars."""
    summary = (
        selected.groupby(group_column)["score"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    summary = summary.sort_values("mean", ascending=False)
    if max_groups is not None:
        summary = summary.head(max_groups)

    order = summary[group_column].tolist()[::-1]
    summary_plot = summary.set_index(group_column).loc[order].reset_index()
    selected_plot = selected.loc[selected[group_column].isin(order)].copy()
    selected_plot[group_column] = pd.Categorical(
        selected_plot[group_column], categories=order, ordered=True
    )

    height = max(6.5, 0.67 * len(order) + 2.8)
    fig, ax = plt.subplots(figsize=(12.5, height))
    y_positions = np.arange(len(order))
    rng = np.random.default_rng(42)
    colors = sns.color_palette("crest", n_colors=max(1, len(order)))

    for y_position, name in enumerate(order):
        values = (
            100.0
            * selected_plot.loc[
                selected_plot[group_column] == name, "score"
            ].to_numpy()
        )
        color = colors[y_position]

        # Draw only the upper half of the violin. For a single value or a
        # zero-variance group, use a compact density glyph because kernel
        # density estimation is undefined.
        if len(values) >= 2 and np.ptp(values) > 1e-12:
            violin = ax.violinplot(
                values,
                positions=[y_position],
                vert=False,
                widths=0.64,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            body = violin["bodies"][0]
            vertices = body.get_paths()[0].vertices
            vertices[:, 1] = np.maximum(vertices[:, 1], y_position)
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_linewidth(1.0)
            body.set_alpha(0.48)
            body.set_zorder(1)
        else:
            ax.plot(
                [values[0], values[0]],
                [y_position, y_position + 0.27],
                color=color,
                linewidth=8,
                alpha=0.40,
                solid_capstyle="round",
                zorder=1,
            )

        ax.boxplot(
            values,
            positions=[y_position - 0.07],
            vert=False,
            widths=0.15,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            boxprops={
                "facecolor": color,
                "edgecolor": "#333333",
                "linewidth": 1.1,
                "alpha": 0.45,
            },
            medianprops={"color": "#222222", "linewidth": 1.4},
            whiskerprops={"color": "#555555", "linewidth": 1.0},
            capprops={"color": "#555555", "linewidth": 1.0},
            zorder=3,
        )

        jitter = rng.uniform(-0.045, 0.045, size=len(values))
        ax.scatter(
            values,
            y_position - 0.25 + jitter,
            color=color,
            edgecolor="white",
            linewidth=0.55,
            s=38,
            alpha=0.90,
            zorder=4,
        )
        ax.scatter(
            100.0 * summary_plot.loc[
                summary_plot[group_column] == name, "mean"
            ].iloc[0],
            y_position + 0.13,
            marker="*",
            color="black",
            edgecolor="white",
            linewidth=0.65,
            s=155,
            zorder=5,
        )

    legend_handles: list[Any] = [
        Patch(
            facecolor="#5B8FA8",
            edgecolor="#5B8FA8",
            alpha=0.48,
            label="Half violin: session distribution",
        ),
        Patch(
            facecolor="#A9C6D4",
            edgecolor="#333333",
            alpha=0.55,
            label="Box: median and interquartile range",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#5B8FA8",
            markeredgecolor="white",
            markersize=7,
            label="Sessions",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="black",
            markeredgecolor="white",
            markersize=13,
            label="Mean",
        ),
    ]
    if np.isfinite(chance):
        ax.axvline(
            100.0 * chance,
            color="#D62728",
            linestyle="--",
            linewidth=1.5,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="#D62728",
                linestyle="--",
                linewidth=1.5,
                label=f"Chance ({100.0 * chance:.1f}%)",
            )
        )

    finite_scores = 100.0 * selected_plot["score"].to_numpy(dtype=float)
    finite_scores = finite_scores[np.isfinite(finite_scores)]
    range_values = finite_scores
    if np.isfinite(chance):
        range_values = np.append(range_values, 100.0 * chance)
    if range_values.size:
        left = max(0.0, float(np.min(range_values)) - 4.0)
        right = min(100.0, float(np.max(range_values)) + 4.0)
        if right - left < 12.0:
            midpoint = 0.5 * (left + right)
            left = max(0.0, midpoint - 6.0)
            right = min(100.0, midpoint + 6.0)
        ax.set_xlim(left, right)

    ax.set_yticks(y_positions, labels=order)
    ax.set_xlabel(f"{metric} (%)")
    ax.set_ylabel(group_column.replace("_", " ").title())
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.55, len(order) - 0.5 + 0.38)
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 1.0))
    _save_figure(fig, output_path)
    return summary


def _plot_session_best(
    selected: pd.DataFrame,
    metric: str,
    chance: float,
    band: str,
    output_path: Path,
) -> None:
    ordered = selected.sort_values("score", ascending=True).copy()
    labels = [
        f"{row.recording}\n{row.feature} + {row.classifier}"
        for row in ordered.itertuples(index=False)
    ]
    values = 100.0 * ordered["score"].to_numpy()

    fig, ax = plt.subplots(figsize=(12, max(5.5, 0.75 * len(ordered) + 2.0)))
    y_positions = np.arange(len(ordered))
    ax.barh(y_positions, values, color="#59A14F", alpha=0.86)
    if np.isfinite(chance):
        ax.axvline(
            100.0 * chance,
            color="#D62728",
            linestyle="--",
            linewidth=1.5,
            label=f"Chance ({100.0 * chance:.1f}%)",
        )
    for y_position, value in zip(y_positions, values):
        ax.text(value + 0.4, y_position, f"{value:.1f}%", va="center")
    ax.set_yticks(y_positions, labels=labels)
    ax.set_xlabel(f"Best {metric} (%)")
    ax.set_ylabel("Recording and selected combination")
    ax.set_title("Best feature-classifier Combinataion")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save_figure(fig, output_path)


def _aggregate_best_confusion_matrices(
    pickle_paths: Iterable[Path],
    included_recording_ids: set[str],
    require_complete_cv: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    pd.DataFrame,
    pd.DataFrame,
]:
    """Sum each recording's saved overall-best confusion matrix.

    Command labels are aligned by name before matrices are added. This avoids
    silently mixing rows or columns if compatible result files store their
    commands in different orders.
    """
    canonical_commands: Optional[list[str]] = None
    summed_counts: Optional[np.ndarray] = None
    selection_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []

    for pickle_path in pickle_paths:
        with pickle_path.open("rb") as handle:
            results = pickle.load(handle)

        if not isinstance(results, Mapping):
            continue

        recording_id = _recording_stem(results, pickle_path)
        if recording_id not in included_recording_ids:
            continue
        recording = _short_recording_name(recording_id)

        best = results.get("best_overall")
        if not isinstance(best, Mapping):
            raise RuntimeError(
                f"{pickle_path.name} has no saved best_overall result."
            )
        feature = str(best.get("feature", ""))
        classifier = str(best.get("model", ""))
        if not feature or not classifier:
            raise RuntimeError(
                f"{pickle_path.name} has an incomplete best_overall entry."
            )

        classes = results.get("classes", {})
        commands_value = classes.get("commands", [])
        if isinstance(commands_value, (str, bytes)):
            commands: list[str] = []
        else:
            commands = [str(command) for command in commands_value]
        if len(commands) < 2 or len(commands) != len(set(commands)):
            raise ValueError(
                f"{pickle_path.name} must contain at least two unique command "
                "labels in results['classes']['commands']."
            )

        try:
            feature_result = results["features"][feature]
            metrics = feature_result["summary"][classifier]
            matrix = np.asarray(
                feature_result["confusion_matrices"][classifier],
                dtype=float,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Could not retrieve the saved best confusion matrix for "
                f"{recording}: {feature} + {classifier}."
            ) from exc

        expected_shape = (len(commands), len(commands))
        if matrix.shape != expected_shape:
            raise ValueError(
                f"Confusion matrix in {pickle_path.name} has shape "
                f"{matrix.shape}; expected {expected_shape}."
            )
        if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
            raise ValueError(
                f"Confusion matrix in {pickle_path.name} contains invalid values."
            )
        if not np.allclose(matrix, np.rint(matrix), atol=1e-8):
            raise ValueError(
                f"Confusion matrix in {pickle_path.name} contains non-count values."
            )
        matrix = np.rint(matrix).astype(np.int64)

        analysis = results.get("analysis", {})
        requested_folds = int(
            analysis.get("cv_folds_used", analysis.get("cv_folds_requested", 0))
            or 0
        )
        successful_folds = int(
            round(float(metrics.get("Successful Folds", requested_folds)))
        )
        prediction_coverage = float(metrics.get("Prediction Coverage", 1.0))
        complete_cv = (
            (requested_folds <= 0 or successful_folds == requested_folds)
            and prediction_coverage >= 1.0 - 1e-12
        )
        if require_complete_cv and not complete_cv:
            raise RuntimeError(
                f"The saved best model for {recording} has incomplete CV "
                f"predictions ({successful_folds}/{requested_folds} folds, "
                f"coverage={prediction_coverage:.3f}). Use "
                "--allow-incomplete-cv only if that is intentional."
            )

        if canonical_commands is None:
            canonical_commands = commands
            summed_counts = np.zeros(expected_shape, dtype=np.int64)
        else:
            if set(commands) != set(canonical_commands):
                missing = sorted(set(canonical_commands) - set(commands))
                extra = sorted(set(commands) - set(canonical_commands))
                raise ValueError(
                    f"Command labels differ in {pickle_path.name}. "
                    f"Missing={missing}; extra={extra}. Matrices cannot be "
                    "summed safely."
                )
            reorder = [commands.index(command) for command in canonical_commands]
            matrix = matrix[np.ix_(reorder, reorder)]

        assert summed_counts is not None
        assert canonical_commands is not None
        summed_counts += matrix

        selection_rows.append(
            {
                "recording_id": recording_id,
                "recording": recording,
                "feature": feature,
                "classifier": classifier,
                "selection_metric": "Macro F1 (saved best_overall)",
                "Accuracy": float(metrics.get("Accuracy", np.nan)),
                "Balanced Accuracy": float(
                    metrics.get("Balanced Accuracy", np.nan)
                ),
                "Macro F1": float(metrics.get("Macro F1", np.nan)),
                "Weighted F1": float(metrics.get("Weighted F1", np.nan)),
                "successful_folds": successful_folds,
                "prediction_coverage": prediction_coverage,
                "complete_cv": complete_cv,
                "matrix_total": int(matrix.sum()),
                "pickle_path": str(pickle_path),
            }
        )

        for true_index, true_command in enumerate(canonical_commands):
            for predicted_index, predicted_command in enumerate(
                canonical_commands
            ):
                cell_rows.append(
                    {
                        "recording_id": recording_id,
                        "recording": recording,
                        "feature": feature,
                        "classifier": classifier,
                        "true_command": true_command,
                        "predicted_command": predicted_command,
                        "count": int(matrix[true_index, predicted_index]),
                    }
                )

    if canonical_commands is None or summed_counts is None:
        raise RuntimeError("No saved best confusion matrices were available.")
    if len(selection_rows) != len(included_recording_ids):
        contributing = {row["recording_id"] for row in selection_rows}
        missing = sorted(included_recording_ids - contributing)
        raise RuntimeError(
            "Not every included recording contributed a best confusion matrix. "
            f"Missing: {missing}."
        )

    row_totals = summed_counts.sum(axis=1, keepdims=True)
    row_percentages = np.divide(
        100.0 * summed_counts,
        row_totals,
        out=np.zeros_like(summed_counts, dtype=float),
        where=row_totals > 0,
    )
    return (
        summed_counts,
        row_percentages,
        canonical_commands,
        pd.DataFrame(selection_rows),
        pd.DataFrame(cell_rows),
    )


def _plot_aggregate_best_confusion_matrix(
    counts: np.ndarray,
    row_percentages: np.ndarray,
    commands: list[str],
    band: str,
    n_recordings: int,
    output_dir: Path,
) -> None:
    """Plot a large-font, row-normalized aggregate confusion matrix."""
    del counts  # Counts remain available in the exported source-data CSV.
    normalized = row_percentages / 100.0
    
    label_renames = {
    "Volume Up": "Increase Volume",
    "Volume Down": "Decrease Volume",
}

    display_commands = [
        label_renames.get(command, command)
        for command in commands
    ]
    
    paper_order = [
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
    ]
    
    if set(display_commands) != set(paper_order):
        raise ValueError(
            "Saved command labels do not match the required paper order. "
            f"Found: {display_commands}"
        )
    
    command_indices = {
        command: index
        for index, command in enumerate(display_commands)
    }
    reorder = [command_indices[command] for command in paper_order]
    
    normalized = normalized[np.ix_(reorder, reorder)]
    display_commands = paper_order

    width = max(15.0, 0.90 * len(commands) + 5.0)
    height = max(13.0, 0.82 * len(commands) + 4.0)
    fig, ax = plt.subplots(figsize=(width, height))


    heatmap = sns.heatmap(
        normalized,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 25},
        linewidths=0.35,
        linecolor="white",
        square=True,
        xticklabels=display_commands,
        yticklabels=display_commands,
        cbar_kws={
            "label": "Classification Accuracy",
            "ticks": np.linspace(0.0, 1, 6),
            "shrink": 0.82,
            "pad": 0.025,
        },
        ax=ax,
    )

    # Match the reference style by using white annotations on dark cells and
    # dark annotations elsewhere.
    for text, value in zip(heatmap.texts, normalized.ravel()):
        text.set_color("white" if value >= 0.50 else "#222222")
        text.set_fontweight("semibold")

    ax.set_title(
        "ExG headphone | Confusion Matrix: User Dependent",
        fontsize=30,
        fontweight="bold",
        pad=20,
    )
    ax.set_xlabel(
        "Predicted Label",
        fontsize=30,
        fontweight="bold",
        labelpad=14,
    )
    ax.set_ylabel(
        "True Label",
        fontsize=30,
        fontweight="bold",
        labelpad=14,
    )
    ax.tick_params(
        axis="x",
        labelrotation=45,
        labelsize=30,
        length=0,
        pad=5,
    )
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.tick_params(
        axis="y",
        labelrotation=0,
        labelsize=30,
        length=0,
    )

    colorbar = heatmap.collections[0].colorbar
    colorbar.ax.tick_params(labelsize=30)
    colorbar.set_label(
        "Classification Accuracy",
        fontsize=30,
        fontweight="bold",
        labelpad=14,
    )
    fig.tight_layout()

    figure_stem = output_dir / "05_aggregate_best_confusion_matrix"
    _save_figure(fig, figure_stem.with_suffix(".png"))
    _save_figure(fig, figure_stem.with_suffix(".pdf"))


def create_plots(
    results_dir: Path,
    pattern: str,
    metric: str,
    output_dir: Path,
    require_complete_cv: bool = True,
    min_session_fraction: float = 1.0,
    top_classifiers: Optional[int] = None,
    show_figures: bool = True,
) -> None:
    """Load result PKLs and create comparison figures and source tables."""
    metric = _metric_name(metric)
    pickle_paths = sorted(results_dir.glob(pattern))
    if not pickle_paths:
        raise FileNotFoundError(
            f"No PKL files matched {pattern!r} in {results_dir}."
        )

    frame, recordings = _load_result_rows(
        pickle_paths,
        metric=metric,
        require_complete_cv=require_complete_cv,
    )
    n_recordings = frame["recording_id"].nunique()
    bands = sorted(frame["band"].unique())
    if len(bands) != 1:
        raise ValueError(
            "The selected files contain multiple frequency ranges: "
            + ", ".join(bands)
            + ". Use a frequency-specific RESULT_PATTERN and plot each band "
            "separately."
        )
    band = bands[0]
    chance_values = frame["chance"].dropna().unique()
    chance = float(np.mean(chance_values)) if len(chance_values) else np.nan

    eligible, pair_counts, minimum_count = _eligible_results(
        frame,
        n_recordings=n_recordings,
        min_session_fraction=min_session_fraction,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Exact source tables make every plotted number auditable.
    frame.sort_values(
        ["recording", "feature", "classifier"]
    ).to_csv(output_dir / "all_feature_classifier_metrics.csv", index=False)
    pair_counts.to_csv(
        output_dir / "feature_classifier_session_counts.csv", index=False
    )

    mean_matrix = _plot_heatmap(
        eligible,
        metric=metric,
        chance=chance,
        band=band,
        n_recordings=n_recordings,
        output_dir=output_dir,
        top_classifiers=top_classifiers,
    )
    mean_matrix.to_csv(
        output_dir / f"mean_{_metric_slug(metric)}_matrix.csv"
    )

    # These two summaries deliberately select the best counterpart separately
    # within each recording. They are useful exploratory plots, but their
    # values are optimistic and should not be reported as held-out estimates.
    feature_best = eligible.loc[
        eligible.groupby(["recording_id", "feature"])["score"].idxmax()
    ].copy()
    feature_best.to_csv(output_dir / "best_classifier_by_feature.csv", index=False)
    feature_summary = _plot_raincloud_comparison(
        feature_best,
        group_column="feature",
        metric=metric,
        chance=chance,
        title=(
            " ExG Headphone | Comaprison of Features"
        ),
        output_path=output_dir / "02_feature_comparison.png",
    )
    feature_summary.to_csv(output_dir / "feature_comparison_summary.csv", index=False)

    classifier_best = eligible.loc[
        eligible.groupby(["recording_id", "classifier"])["score"].idxmax()
    ].copy()
    classifier_best.to_csv(
        output_dir / "best_feature_by_classifier.csv", index=False
    )
    classifier_summary = _plot_raincloud_comparison(
        classifier_best,
        group_column="classifier",
        metric=metric,
        chance=chance,
        title=(
            "ExG Headphone | Comparison of Classifiers"
        ),
        output_path=output_dir / "03_classifier_comparison.png",
        max_groups=top_classifiers,
    )
    classifier_summary.to_csv(
        output_dir / "classifier_comparison_summary.csv", index=False
    )

    session_best = eligible.loc[
        eligible.groupby("recording_id")["score"].idxmax()
    ].copy()
    session_best.to_csv(output_dir / "best_result_by_recording.csv", index=False)
    _plot_session_best(
        session_best,
        metric=metric,
        chance=chance,
        band=band,
        output_path=output_dir / "04_best_result_by_recording.png",
    )

    # Each recording contributes the confusion matrix associated with its
    # saved overall-best (Macro F1-selected) feature-classifier pair. Matrices
    # are aligned by command name before summation.
    (
        aggregate_counts,
        aggregate_percentages,
        aggregate_commands,
        best_confusion_selections,
        best_confusion_cells,
    ) = _aggregate_best_confusion_matrices(
        pickle_paths,
        included_recording_ids=set(frame["recording_id"].unique()),
        require_complete_cv=require_complete_cv,
    )
    counts_frame = pd.DataFrame(
        aggregate_counts,
        index=aggregate_commands,
        columns=aggregate_commands,
    )
    percentages_frame = pd.DataFrame(
        aggregate_percentages,
        index=aggregate_commands,
        columns=aggregate_commands,
    )
    counts_frame.to_csv(
        output_dir / "aggregate_best_confusion_matrix_counts.csv",
        index_label="true_command",
    )
    percentages_frame.to_csv(
        output_dir / "aggregate_best_confusion_matrix_row_percentages.csv",
        index_label="true_command",
    )
    best_confusion_selections.sort_values("recording").to_csv(
        output_dir / "aggregate_best_confusion_matrix_selections.csv",
        index=False,
    )
    best_confusion_cells.sort_values(
        ["recording", "true_command", "predicted_command"]
    ).to_csv(
        output_dir / "aggregate_best_confusion_matrix_by_recording.csv",
        index=False,
    )
    _plot_aggregate_best_confusion_matrix(
        aggregate_counts,
        aggregate_percentages,
        aggregate_commands,
        band=band,
        n_recordings=len(best_confusion_selections),
        output_dir=output_dir,
    )

    print(f"Loaded {n_recordings} recording(s) from {len(pickle_paths)} PKL file(s).")
    print(f"Band: {band} | Metric: {metric}")
    print(
        "Eligible feature-classifier combinations required at least "
        f"{minimum_count}/{n_recordings} recordings."
    )
    print(f"Saved figures and source tables: {output_dir}")
    print(
        "Aggregate confusion matrix: summed the saved overall-best matrix from "
        f"each of {len(best_confusion_selections)} recording(s). Cell colors "
        "and annotations show row-normalized rates from 0 to 1; summed counts "
        "remain available in the source-data CSV."
    )


    if show_figures:
        plt.show()
    else:
        plt.close("all")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot comparisons from silent ExG result PKL files."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory containing the saved PKL result files.",
    )
    parser.add_argument(
        "--pattern",
        default=RESULT_PATTERN,
        help="Filename glob selecting one frequency condition.",
    )
    parser.add_argument(
        "--metric",
        choices=("balanced_accuracy", "macro_f1", "accuracy"),
        default=_metric_slug(_metric_name(METRIC)),
        help="Metric to display.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: results/figures/<band inferred from pattern>.",
    )
    parser.add_argument(
        "--top-classifiers",
        type=int,
        default=TOP_CLASSIFIERS,
        help="Optionally limit plots to the top N classifiers.",
    )
    parser.add_argument(
        "--allow-incomplete-cv",
        action="store_true",
        help="Include models that did not produce predictions in every fold.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without opening plot windows.",
    )
    # parse_known_args keeps Spyder/Jupyter-specific arguments from blocking a run.
    arguments, _ = parser.parse_known_args()
    return arguments


def main() -> None:
    args = _parse_arguments()
    inferred_folder = "band-1-50Hz"
    match = re.search(r"band-([0-9.]+)-([0-9.]+)Hz", args.pattern)
    if match:
        inferred_folder = f"band-{match.group(1)}-{match.group(2)}Hz"
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.results_dir / "figures" / inferred_folder
    )

    sns.set_theme(
    style="whitegrid",
    context="talk",
    font_scale=1.2,
    rc={
        "axes.titlesize": 30,
        "axes.labelsize": 30,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 20,
        "legend.title_fontsize": 20,
        },
    )
    
    create_plots(
        results_dir=args.results_dir.expanduser().resolve(),
        pattern=args.pattern,
        metric=args.metric,
        output_dir=output_dir.expanduser().resolve(),
        require_complete_cv=(
            REQUIRE_COMPLETE_CV and not args.allow_incomplete_cv
        ),
        min_session_fraction=MIN_SESSION_FRACTION,
        top_classifiers=args.top_classifiers,
        show_figures=(SHOW_FIGURES and not args.no_show),
    )


if __name__ == "__main__":
    main()