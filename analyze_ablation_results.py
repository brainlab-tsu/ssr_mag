#!/usr/bin/env python
"""Participant-level analysis of controlled silent-speech ablations.

The five random seeds are computational repetitions, not independent biological
observations. This script therefore averages seeds within participant and model
before calculating group summaries or paired inferential statistics.

In Spyder, edit the CONFIGURATION cell and press Run (F5).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


# %% =============================================================================
# SPYDER CONFIGURATION -- EDIT ONLY THIS SECTION
# =============================================================================

USE_COMMAND_LINE_ARGUMENTS = False

SCRIPT_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

RESULTS_FILE = (
    SCRIPT_DIR
    / "results"
    / "controlled_ablation_original_recipe"
    / "ablation_results_long.csv"
)

ANALYSIS_OUTPUT_DIRECTORY = (
    SCRIPT_DIR
    / "results"
    / "controlled_ablation_original_recipe"
    / "analysis"
)

REFERENCE_VARIANT = "full"
CHANCE_LEVEL = 1 / 12
BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_SEED = 2026

# If True, analysis stops when observed model/subject groups contain unequal
# numbers of seeds or unequal numbers of participants. Keep True for the paper.
REQUIRE_COMPLETE_OBSERVED_DESIGN = True

# Calibration-curve figure: held-out test performance at these calibration
# levels. The script stops with a clear message if any requested curve is
# incomplete, preventing a partial run from being presented as a full curve.
CALIBRATION_CURVE_LEVELS = [0, 5, 10, 15, 20]
CALIBRATION_CURVE_METRIC = "balanced_accuracy"
CALIBRATION_CURVE_VARIANTS = [
    "no_augmentation",
    "no_se",
    "no_attention",
    "full",
]
REQUIRE_COMPLETE_CALIBRATION_CURVE = True


# %% =============================================================================
# ANALYSIS -- NO EDITING NEEDED BELOW THIS LINE
# =============================================================================

METRICS = ["accuracy", "balanced_accuracy", "macro_f1"]

DISPLAY_NAMES = {
    "no_augmentation": "No augmentation",
    "no_se": "No SE",
    "no_attention": "No attention",
    "full": "Complete model",
}

VARIANT_ORDER = [
    "no_augmentation",
    "no_se",
    "no_attention",
    "full",
]

CURVE_STYLES = {
    "no_augmentation": {
        "color": "#E69F00",
        "marker": "s",
        "linestyle": "-",
    },
    "no_se": {
        "color": "#56B4E9",
        "marker": "^",
        "linestyle": "-",
    },
    "no_attention": {
        "color": "#CC79A7",
        "marker": "D",
        "linestyle": "-",
    },
    "full": {
        "color": "#000000",
        "marker": "*",
        "linestyle": "-",
    },
}


def holm_adjust(p_values):
    """Holm step-down family-wise error correction."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running_maximum = 0.0
    number_of_tests = len(p_values)

    for rank, index in enumerate(order):
        candidate = (number_of_tests - rank) * p_values[index]
        running_maximum = max(running_maximum, candidate)
        adjusted[index] = min(1.0, running_maximum)

    return adjusted


def bootstrap_mean_ci(values, rng, repetitions):
    """Percentile bootstrap CI with participants as the resampling unit."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), float(values[0])

    draws = rng.choice(
        values,
        size=(repetitions, len(values)),
        replace=True,
    ).mean(axis=1)

    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def rank_biserial_correlation(differences):
    """Paired rank-biserial effect size; positive means full model is higher."""
    differences = np.asarray(differences, dtype=float)
    differences = differences[~np.isclose(differences, 0.0)]

    if len(differences) == 0:
        return 0.0

    ranks = rankdata(np.abs(differences), method="average")
    positive = ranks[differences > 0].sum()
    negative = ranks[differences < 0].sum()
    denominator = positive + negative

    return float((positive - negative) / denominator)


def validate_run_table(data):
    required = {
        "variant",
        "seed",
        "subject",
        "calibration_trials_per_class",
        *METRICS,
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    run_keys = [
        "variant",
        "seed",
        "subject",
        "calibration_trials_per_class",
    ]
    duplicated = data.duplicated(run_keys, keep=False)
    if duplicated.any():
        examples = data.loc[duplicated, run_keys].head().to_dict("records")
        raise ValueError(f"Duplicate model runs detected. Examples: {examples}")

    if data[METRICS].isna().any().any():
        raise ValueError("NaN values were found in one or more test metrics")


def build_completeness_table(data):
    return (
        data.groupby(
            [
                "calibration_trials_per_class",
                "variant",
                "subject",
            ],
            as_index=False,
        )
        .agg(
            n_seeds=("seed", "nunique"),
            seed_values=("seed", lambda values: ",".join(map(str, sorted(values)))),
        )
    )


def verify_observed_design(completeness):
    """Detect partial runs without requiring every variant at every calibration."""
    problems = []

    for calibration, frame in completeness.groupby(
        "calibration_trials_per_class"
    ):
        maximum_seed_count = int(frame["n_seeds"].max())
        unequal_seeds = frame[frame["n_seeds"] != maximum_seed_count]
        if not unequal_seeds.empty:
            problems.append(f"calibration={calibration}: unequal seed counts")

        participant_counts = frame.groupby("variant")["subject"].nunique()
        if participant_counts.nunique() > 1:
            problems.append(
                f"calibration={calibration}: unequal participant counts "
                f"{participant_counts.to_dict()}"
            )

    if problems:
        message = (
            "The observed ablation design is incomplete:\n- "
            + "\n- ".join(problems)
        )
        if REQUIRE_COMPLETE_OBSERVED_DESIGN:
            raise ValueError(message)
        print(f"WARNING:\n{message}")


def aggregate_seeds_within_participant(data):
    """Create one inferential observation per participant and model."""
    aggregation = {metric: "mean" for metric in METRICS}
    aggregation["seed"] = "nunique"

    return (
        data.groupby(
            [
                "variant",
                "subject",
                "calibration_trials_per_class",
            ],
            as_index=False,
        )
        .agg(aggregation)
        .rename(columns={"seed": "n_seeds_averaged"})
    )


def create_seed_variability_table(data):
    rows = []

    for keys, frame in data.groupby(
        [
            "variant",
            "subject",
            "calibration_trials_per_class",
        ]
    ):
        variant, subject, calibration = keys
        for metric in METRICS:
            values = frame[metric].to_numpy(dtype=float)
            rows.append(
                {
                    "variant": variant,
                    "subject": subject,
                    "calibration_trials_per_class": calibration,
                    "metric": metric,
                    "n_seeds": len(values),
                    "seed_mean": values.mean(),
                    "seed_sd": values.std(ddof=1) if len(values) > 1 else np.nan,
                    "seed_minimum": values.min(),
                    "seed_maximum": values.max(),
                }
            )

    return pd.DataFrame(rows)


def create_group_summary(participant_data, rng):
    rows = []

    for keys, frame in participant_data.groupby(
        ["variant", "calibration_trials_per_class"]
    ):
        variant, calibration = keys

        for metric in METRICS:
            values = frame[metric].to_numpy(dtype=float)
            ci_low, ci_high = bootstrap_mean_ci(
                values,
                rng,
                BOOTSTRAP_REPETITIONS,
            )

            rows.append(
                {
                    "variant": variant,
                    "calibration_trials_per_class": calibration,
                    "metric": metric,
                    "n_participants": len(values),
                    "participant_mean": values.mean(),
                    "participant_sd": values.std(ddof=1) if len(values) > 1 else np.nan,
                    "participant_median": np.median(values),
                    "participant_bootstrap_ci_low": ci_low,
                    "participant_bootstrap_ci_high": ci_high,
                    "minimum_seeds_averaged": frame["n_seeds_averaged"].min(),
                    "maximum_seeds_averaged": frame["n_seeds_averaged"].max(),
                }
            )

    return pd.DataFrame(rows)


def paired_full_model_tests(participant_data, metric, calibration, rng):
    """Paired tests across participants after seed averaging."""
    frame = participant_data[
        participant_data["calibration_trials_per_class"] == calibration
    ]

    reference = (
        frame[frame["variant"] == REFERENCE_VARIANT][["subject", metric]]
        .rename(columns={metric: "reference_score"})
    )

    if reference.empty:
        return []

    rows = []
    comparison_variants = sorted(set(frame["variant"]) - {REFERENCE_VARIANT})

    for variant in comparison_variants:
        comparison = (
            frame[frame["variant"] == variant][["subject", metric]]
            .rename(columns={metric: "comparison_score"})
        )

        paired = reference.merge(
            comparison,
            on="subject",
            how="inner",
            validate="one_to_one",
        )

        if len(paired) < 2:
            continue

        differences = (
            paired["reference_score"] - paired["comparison_score"]
        ).to_numpy(dtype=float)

        if np.allclose(differences, 0.0):
            statistic = 0.0
            p_value = 1.0
        else:
            result = wilcoxon(
                differences,
                alternative="two-sided",
                zero_method="pratt",
            )
            statistic = float(result.statistic)
            p_value = float(result.pvalue)

        ci_low, ci_high = bootstrap_mean_ci(
            differences,
            rng,
            BOOTSTRAP_REPETITIONS,
        )

        rows.append(
            {
                "calibration_trials_per_class": calibration,
                "metric": metric,
                "reference": REFERENCE_VARIANT,
                "comparison": variant,
                "n_participants": len(paired),
                "mean_reference_minus_comparison": differences.mean(),
                "median_reference_minus_comparison": np.median(differences),
                "paired_difference_ci_low": ci_low,
                "paired_difference_ci_high": ci_high,
                "rank_biserial_correlation": rank_biserial_correlation(differences),
                "wilcoxon_statistic": statistic,
                "p_unadjusted": p_value,
            }
        )

    if rows:
        adjusted = holm_adjust([row["p_unadjusted"] for row in rows])
        for row, adjusted_p in zip(rows, adjusted):
            row["p_holm"] = adjusted_p

    return rows


def plot_participant_results(participant_data, calibration, output):
    """Half violin + box + participant points + black-star mean."""
    frame = participant_data[
        participant_data["calibration_trials_per_class"] == calibration
    ]
    order = [
        variant
        for variant in VARIANT_ORDER
        if variant in set(frame["variant"])
    ]

    if not order:
        return

    positions = np.arange(len(order), dtype=float)
    figure, axis = plt.subplots(figsize=(10, 6.5))
    random_generator = np.random.default_rng(42)

    for position, variant in zip(positions, order):
        values = frame.loc[
            frame["variant"] == variant,
            "balanced_accuracy",
        ].to_numpy(dtype=float)

        if len(values) > 1 and not np.allclose(values, values[0]):
            violin = axis.violinplot(
                values,
                positions=[position],
                widths=0.80,
                showextrema=False,
            )

            for body in violin["bodies"]:
                vertices = body.get_paths()[0].vertices
                vertices[:, 0] = np.minimum(vertices[:, 0], position)
                body.set_facecolor("#77AADD")
                body.set_edgecolor("#336699")
                body.set_alpha(0.50)

        axis.boxplot(
            values,
            positions=[position],
            widths=0.18,
            showfliers=False,
            patch_artist=True,
            boxprops={
                "facecolor": "white",
                "edgecolor": "#336699",
                "linewidth": 1.5,
            },
            medianprops={"color": "#336699", "linewidth": 1.8},
            whiskerprops={"color": "#336699", "linewidth": 1.3},
            capprops={"color": "#336699", "linewidth": 1.3},
        )

        jitter = random_generator.uniform(0.08, 0.28, size=len(values))
        axis.scatter(
            np.full(len(values), position) + jitter,
            values,
            s=42,
            color="#336699",
            edgecolor="white",
            linewidth=0.5,
            alpha=0.90,
            zorder=3,
        )

        axis.scatter(
            position,
            values.mean(),
            marker="*",
            s=190,
            color="black",
            zorder=5,
        )

    axis.axhline(
        CHANCE_LEVEL,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label=f"Chance ({CHANCE_LEVEL:.1%})",
    )

    axis.set_xticks(
        positions,
        [DISPLAY_NAMES.get(variant, variant) for variant in order],
        rotation=25,
        ha="right",
    )
    axis.set_ylabel("Balanced Accuracy", fontsize=15, fontweight="bold")
    axis.set_xlabel("Model Variant", fontsize=15, fontweight="bold")
    axis.set_title(
        f"Ablation Study | {calibration} Calibration Trials per Class",
        fontsize=17,
        fontweight="bold",
        pad=14,
    )
    axis.set_ylim(0, 1)
    axis.tick_params(axis="both", labelsize=12)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, fontsize=11, loc="lower right")

    figure.tight_layout()
    figure.savefig(
        output / f"ablation_balanced_accuracy_cal_{calibration}.png",
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def plot_calibration_curves(group_summary, output):
    """Plot participant-level mean test performance with bootstrap 95% CIs."""
    if CALIBRATION_CURVE_METRIC not in METRICS:
        raise ValueError(
            f"Unknown calibration-curve metric: {CALIBRATION_CURVE_METRIC}"
        )

    curve_data = group_summary[
        (group_summary["metric"] == CALIBRATION_CURVE_METRIC)
        & group_summary["variant"].isin(CALIBRATION_CURVE_VARIANTS)
        & group_summary["calibration_trials_per_class"].isin(
            CALIBRATION_CURVE_LEVELS
        )
    ].copy()

    observed_pairs = set(
        zip(
            curve_data["variant"],
            curve_data["calibration_trials_per_class"],
        )
    )
    expected_pairs = {
        (variant, calibration)
        for variant in CALIBRATION_CURVE_VARIANTS
        for calibration in CALIBRATION_CURVE_LEVELS
    }
    missing_pairs = sorted(expected_pairs - observed_pairs)

    if missing_pairs:
        preview = ", ".join(
            f"{variant}@{calibration}"
            for variant, calibration in missing_pairs[:12]
        )
        if len(missing_pairs) > 12:
            preview += f", ... ({len(missing_pairs)} missing total)"

        message = (
            "Calibration curve is incomplete. Missing variant@calibration "
            f"results: {preview}. Run the training script with "
            "CALIBRATION_TRIALS_PER_CLASS = [0, 5, 10, 15, 20]."
        )
        if REQUIRE_COMPLETE_CALIBRATION_CURVE:
            raise ValueError(message)
        print(f"WARNING: {message}")

    if curve_data.empty:
        return

    curve_data = curve_data.sort_values(
        ["variant", "calibration_trials_per_class"]
    )
    curve_data.to_csv(
        output / "ablation_calibration_curve_balanced_accuracy.csv",
        index=False,
    )

    figure, axis = plt.subplots(figsize=(10.5, 7.0))

    for variant in CALIBRATION_CURVE_VARIANTS:
        variant_data = curve_data[
            curve_data["variant"] == variant
        ].sort_values("calibration_trials_per_class")

        if variant_data.empty:
            continue

        style = CURVE_STYLES[variant]
        x_values = variant_data[
            "calibration_trials_per_class"
        ].to_numpy(dtype=float)
        means = variant_data["participant_mean"].to_numpy(dtype=float)
        ci_low = variant_data[
            "participant_bootstrap_ci_low"
        ].to_numpy(dtype=float)
        ci_high = variant_data[
            "participant_bootstrap_ci_high"
        ].to_numpy(dtype=float)

        is_full_model = variant == REFERENCE_VARIANT
        axis.plot(
            x_values,
            means,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=3.0 if is_full_model else 2.2,
            markersize=11 if is_full_model else 7,
            markeredgecolor="white" if not is_full_model else "black",
            markeredgewidth=0.8,
            label=DISPLAY_NAMES.get(variant, variant),
            zorder=5 if is_full_model else 3,
        )
        axis.fill_between(
            x_values,
            ci_low,
            ci_high,
            color=style["color"],
            alpha=0.12 if is_full_model else 0.09,
            linewidth=0,
            zorder=1,
        )

    axis.axhline(
        CHANCE_LEVEL,
        color="#666666",
        linestyle=":",
        linewidth=1.8,
        label=f"Chance ({CHANCE_LEVEL:.1%})",
        zorder=0,
    )
    axis.set_xticks(CALIBRATION_CURVE_LEVELS)
    axis.set_xlim(
        min(CALIBRATION_CURVE_LEVELS) - 0.7,
        max(CALIBRATION_CURVE_LEVELS) + 0.7,
    )
    axis.set_ylim(0, 1)
    axis.set_xlabel(
        "Calibration Trials per Class",
        fontsize=15,
        fontweight="bold",
    )
    axis.set_ylabel(
        "Held-out Test Balanced Accuracy",
        fontsize=15,
        fontweight="bold",
    )
    axis.set_title(
        "Calibration Curves Across Model Ablations",
        fontsize=18,
        fontweight="bold",
        pad=15,
    )
    axis.tick_params(axis="both", labelsize=13)
    axis.grid(axis="both", alpha=0.22)
    axis.legend(
        frameon=False,
        fontsize=11,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )

    figure.tight_layout()
    figure.savefig(
        output / "ablation_calibration_curves_balanced_accuracy.png",
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def main(input_file: Path, output: Path):
    if not input_file.is_file():
        raise FileNotFoundError(
            "Ablation results were not found. Update RESULTS_FILE in the "
            "Spyder configuration cell.\n"
            f"Current RESULTS_FILE:\n{input_file.resolve()}"
        )

    data = pd.read_csv(input_file)
    # Restrict every table, plot, and statistical test to the four retained
    # variants, even when the input CSV contains legacy rows.
    data = data[data["variant"].isin(VARIANT_ORDER)].copy()
    if data.empty:
        raise ValueError(
            "No retained ablation variants were found in the results file."
        )
    validate_run_table(data)
    output.mkdir(parents=True, exist_ok=True)

    completeness = build_completeness_table(data)
    completeness.to_csv(output / "design_completeness.csv", index=False)
    verify_observed_design(completeness)

    participant_data = aggregate_seeds_within_participant(data)
    participant_data.to_csv(output / "participant_level_metrics.csv", index=False)

    seed_variability = create_seed_variability_table(data)
    seed_variability.to_csv(
        output / "seed_variability_by_participant.csv",
        index=False,
    )

    random_generator = np.random.default_rng(BOOTSTRAP_SEED)
    group_summary = create_group_summary(participant_data, random_generator)
    group_summary.to_csv(
        output / "ablation_participant_summary_with_ci.csv",
        index=False,
    )

    plot_calibration_curves(group_summary, output)

    test_rows = []
    calibration_values = sorted(
        participant_data["calibration_trials_per_class"].unique()
    )

    for calibration in calibration_values:
        for metric in METRICS:
            test_rows.extend(
                paired_full_model_tests(
                    participant_data,
                    metric,
                    calibration,
                    random_generator,
                )
            )

        plot_participant_results(participant_data, calibration, output)

    tests = pd.DataFrame(test_rows)
    tests.to_csv(
        output / "paired_participant_full_vs_ablation_tests.csv",
        index=False,
    )

    print("Analysis complete.")
    print(f"Raw computational runs: {len(data)}")
    print(f"Participant-level observations: {len(participant_data)}")
    print(f"Unique participants: {participant_data['subject'].nunique()}")
    print(f"Results saved to:\n{output.resolve()}")


if __name__ == "__main__":
    if USE_COMMAND_LINE_ARGUMENTS:
        parser = argparse.ArgumentParser()
        parser.add_argument("--input", type=Path, default=RESULTS_FILE)
        parser.add_argument(
            "--output",
            type=Path,
            default=ANALYSIS_OUTPUT_DIRECTORY,
        )
        arguments = parser.parse_args()
        input_file = arguments.input
        output_directory = arguments.output
    else:
        input_file = Path(RESULTS_FILE)
        output_directory = Path(ANALYSIS_OUTPUT_DIRECTORY)

    main(input_file, output_directory)
