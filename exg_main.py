"""Spyder- and terminal-friendly runner for facial-ExG decoding.

Spyder
-------
Edit the clearly marked ``SPYDER / NO-ARGUMENT SETTINGS`` block below, open
this file in Spyder, and press Run.  Paths are anchored to this file rather
than Spyder's current working directory.

Terminal
--------
Run ``python main.py`` to use the same settings, or add command-line options
to override them.  Run ``python main.py --help`` for all options.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from exg_evaluation import regenerate_compact_json_summary, run_exg_evaluation
from exg_feature_extraction import VALID_FEATURES


SCRIPT_DIR = Path(__file__).resolve().parent


# =============================================================================
# SPYDER / NO-ARGUMENT SETTINGS -- edit this block for routine analyses
# =============================================================================
# With the recommended project layout, these paths do not need to be changed:
#
# ExG_Silent/
# |-- main.py and the six exg_*.py modules
# `-- EXG_data_commands/
#     |-- Metadata/P002/S001/*_SSR_metadata.json
#     |-- sub-P002/ses-S001/headphone/*.xdf
#     `-- results/                         (created automatically)
DATA_DIR = SCRIPT_DIR / "EXG_data_commands"
METADATA_DIR: Optional[Path] = DATA_DIR / "Metadata"
RESULTS_DIR = DATA_DIR / "results" / "opm_matched"

FEATURES_TO_TEST = (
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
)

CV_FOLDS = 8
EPOCH_START_SECONDS = 0.0
EPOCH_END_SECONDS: Optional[float] = None  # None = metadata duration (1.5 s)
LOW_CUT_HZ = 1.0
HIGH_CUT_HZ = 50.0
TARGET_FS_HZ: Optional[float] = None       # None = retain native 500 Hz
AVERAGE_REFERENCE = False                 # preferable default for facial EMG
GROUPED_CV = False                         # matches the primary OPM analysis
RANDOM_STATE = 42
OVERWRITE_RESULTS = False
SESSION_LIMIT: Optional[int] = None        # e.g. 1 for a quick first-session test
# =============================================================================

# Backward-compatible name for code that imported the previous constant.
DEFAULT_FEATURES = FEATURES_TO_TEST


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "session"


def _frequency_token(value: float) -> str:
    """Return a compact filename-safe representation of one frequency."""
    return f"{float(value):.6g}".replace("-", "m").replace(".", "p")


def _result_band_suffix(low_cut: float, high_cut: float) -> str:
    """Keep legacy 1–240 filenames and tag every exploratory passband."""
    if abs(float(low_cut) - 1.0) < 1e-9 and abs(float(high_cut) - 240.0) < 1e-9:
        return ""
    return (
        f"_band-{_frequency_token(low_cut)}-"
        f"{_frequency_token(high_cut)}Hz"
    )


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.split(r"[^a-z0-9]+", value.lower())
        if len(token) >= 2
    }


def _metadata_identity(path: Path) -> Dict[str, str]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except Exception:
        return {}
    if not isinstance(metadata, dict):
        return {}
    return {
        "subject": str(
            metadata.get("subject_folder_name", metadata.get("subject", ""))
        ),
        "session": str(
            metadata.get("session_folder_name", metadata.get("session", ""))
        ),
        "run_id": str(metadata.get("run_id", "")),
    }


def _pair_metadata(xdf_path: Path, candidates: Sequence[Path]) -> Path:
    """Pair an XDF with metadata without silently guessing between ties."""
    if not candidates:
        raise FileNotFoundError("No *_SSR_metadata.json files were found.")

    same_directory = [path for path in candidates if path.parent == xdf_path.parent]
    if len(same_directory) == 1:
        return same_directory[0]

    xdf_stem = xdf_path.stem.lower()
    xdf_tokens = _tokens(xdf_stem)
    scored: list[tuple[int, Path]] = []

    for candidate in candidates:
        candidate_core = candidate.stem.lower().removesuffix("_ssr_metadata")
        candidate_tokens = _tokens(candidate_core)
        identity = _metadata_identity(candidate)
        score = len(xdf_tokens & candidate_tokens) * 10

        if candidate_core and (
            candidate_core in xdf_stem or xdf_stem in candidate_core
        ):
            score += 1_000
        if candidate.parent == xdf_path.parent:
            score += 100

        for field, weight in (("subject", 100), ("session", 100), ("run_id", 500)):
            normalized = identity.get(field, "").lower().strip()
            if normalized and normalized in xdf_stem:
                score += weight
            elif normalized and normalized in xdf_path.as_posix().lower():
                score += weight // 2

        scored.append((score, candidate))

    scored.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    best_score = scored[0][0]
    best = [path for score, path in scored if score == best_score]
    if best_score <= 0:
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            f"No metadata filename or identity matches {xdf_path.name}. "
            "Place the matching JSON beside the XDF or use --metadata-file."
        )
    if len(best) > 1:
        choices = "\n  - ".join(str(path) for path in best)
        raise ValueError(
            f"Metadata pairing is ambiguous for {xdf_path.name}:\n  - {choices}\n"
            "Use --metadata-file for a single recording."
        )
    return best[0]


def _summary_json_path(pickle_path: Path) -> Path:
    return pickle_path.with_name(pickle_path.stem + "_summary.json")


def _session_best_record(
    xdf_path: Path,
    output_path: Path,
    results: Dict[str, Any],
    *,
    status: str,
) -> Dict[str, Any]:
    """Create the compact information printed in the final batch summary."""
    primary = results.get("primary_matched")
    sensitivity = results.get("sensitivity_analysis", {})
    best = results.get("best_overall")

    primary_confusion = results.get("primary_matched_confusion_matrix")
    best_confusion = results.get("overall_best_confusion_matrix")
    if isinstance(primary, dict) and primary_confusion is None:
        try:
            primary_confusion = results["features"][primary["feature"]][
                "confusion_matrices"
            ][primary["model"]]
        except (KeyError, TypeError):
            primary_confusion = None
    if isinstance(best, dict) and best_confusion is None:
        try:
            best_confusion = results["features"][best["feature"]][
                "confusion_matrices"
            ][best["model"]]
        except (KeyError, TypeError):
            best_confusion = None

    return {
        "session": xdf_path.name,
        "status": status,
        "primary": primary,
        "sensitivity": sensitivity,
        "sensitivity_best": best,
        "primary_confusion": primary_confusion,
        "sensitivity_best_confusion": best_confusion,
        "chance_level": results.get("analysis", {}).get("chance_level"),
        "pickle_path": str(output_path),
        "json_path": str(_summary_json_path(output_path)),
    }


def _load_existing_summary(summary_path: Path) -> Optional[Dict[str, Any]]:
    """Read either the compact or legacy JSON for a previously analyzed session."""
    if not summary_path.is_file():
        return None
    try:
        with summary_path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except Exception:
        return None
    if not isinstance(value, dict):
        return None

    # Compact summaries use ``overall_best`` and keep metrics in a nested
    # object. Normalize that layout for the batch-summary printer while still
    # accepting JSON files created by the earlier full-summary format.
    if "best_overall" not in value and isinstance(
        value.get("overall_best"), dict
    ):
        compact_best = value["overall_best"]
        metrics = compact_best.get("metrics", {})
        value["best_overall"] = {
            "feature": compact_best.get("feature"),
            "model": compact_best.get("classifier"),
            **(metrics if isinstance(metrics, dict) else {}),
        }
    if isinstance(value.get("primary_matched"), dict):
        compact_primary = value["primary_matched"]
        metrics = compact_primary.get("metrics", {})
        if "model" not in compact_primary:
            value["primary_matched"] = {
                "feature": compact_primary.get("feature"),
                "model": compact_primary.get("classifier"),
                **(metrics if isinstance(metrics, dict) else {}),
            }
    if isinstance(value.get("sensitivity_analysis"), dict):
        normalized_sensitivity = {}
        for name, selection in value["sensitivity_analysis"].items():
            if not isinstance(selection, dict):
                continue
            metrics = selection.get("metrics", {})
            normalized_sensitivity[name] = {
                "feature": selection.get("feature"),
                "model": selection.get("classifier", selection.get("model")),
                **(metrics if isinstance(metrics, dict) else {}),
            }
        value["sensitivity_analysis"] = normalized_sensitivity
    return value


def _summary_statistics(values: Sequence[float]) -> Dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def _save_group_summary(
    records: Sequence[Dict[str, Any]], results_dir: Path
) -> tuple[Path, Path, Path]:
    """Save participant-level and pooled primary/sensitivity outputs."""
    valid = [record for record in records if isinstance(record.get("primary"), dict)]
    if not valid:
        raise ValueError("No primary participant results are available to aggregate.")

    rows = []
    primary_confusions = []
    optimized_confusions = []
    for record in valid:
        primary = record["primary"]
        sensitivity = record.get("sensitivity", {})
        covariance_best = sensitivity.get("covariance_best_classifier", {})
        ridge_best = sensitivity.get("ridge_best_feature", {})
        optimized = record.get("sensitivity_best")
        row = {
            "recording": record["session"],
            "primary_feature": primary.get("feature"),
            "primary_classifier": primary.get("model"),
            "primary_accuracy": primary.get("Accuracy"),
            "primary_balanced_accuracy": primary.get("Balanced Accuracy"),
            "primary_macro_f1": primary.get("Macro F1"),
            "covariance_best_classifier": covariance_best.get("model"),
            "covariance_best_accuracy": covariance_best.get("Accuracy"),
            "ridge_best_feature": ridge_best.get("feature"),
            "ridge_best_feature_accuracy": ridge_best.get("Accuracy"),
            "optimized_feature": (
                optimized.get("feature") if isinstance(optimized, dict) else None
            ),
            "optimized_classifier": (
                optimized.get("model") if isinstance(optimized, dict) else None
            ),
            "optimized_accuracy": (
                optimized.get("Accuracy") if isinstance(optimized, dict) else None
            ),
        }
        rows.append(row)

        if record.get("primary_confusion") is not None:
            primary_confusions.append(np.asarray(record["primary_confusion"], dtype=int))
        if record.get("sensitivity_best_confusion") is not None:
            optimized_confusions.append(
                np.asarray(record["sensitivity_best_confusion"], dtype=int)
            )

    primary_accuracy = [float(row["primary_accuracy"]) for row in rows]
    optimized_accuracy = [
        float(row["optimized_accuracy"])
        for row in rows
        if row["optimized_accuracy"] is not None
    ]
    covariance_best_accuracy = [
        float(row["covariance_best_accuracy"])
        for row in rows
        if row["covariance_best_accuracy"] is not None
    ]
    ridge_best_feature_accuracy = [
        float(row["ridge_best_feature_accuracy"])
        for row in rows
        if row["ridge_best_feature_accuracy"] is not None
    ]
    summary = {
        "analysis": "OPM-matched ExG headphone group summary",
        "primary": {
            "feature": "covar",
            "classifier": "RidgeClassifier",
            "accuracy": _summary_statistics(primary_accuracy),
        },
        "secondary_exg_sensitivity": {
            "covariance_best_classifier": {
                "selection": "covariance fixed; best classifier per participant",
                "accuracy": _summary_statistics(covariance_best_accuracy),
            },
            "ridge_best_feature": {
                "selection": "Ridge fixed; best feature per participant",
                "accuracy": _summary_statistics(ridge_best_feature_accuracy),
            },
            "best_feature_classifier": {
                "selection": "best feature and classifier per participant",
                "accuracy": _summary_statistics(optimized_accuracy),
            },
        },
        "participants": rows,
    }

    json_path = results_dir / "exg_opm_matched_group_summary.json"
    csv_path = results_dir / "exg_opm_matched_participant_results.csv"
    npz_path = results_dir / "exg_opm_matched_confusion_matrices.npz"

    temporary_json = json_path.with_suffix(".json.tmp")
    with temporary_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    temporary_json.replace(json_path)

    temporary_csv = csv_path.with_suffix(".csv.tmp")
    with temporary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary_csv.replace(csv_path)

    primary_pooled = (
        np.sum(primary_confusions, axis=0)
        if primary_confusions
        else np.empty((0, 0), dtype=int)
    )
    optimized_pooled = (
        np.sum(optimized_confusions, axis=0)
        if optimized_confusions
        else np.empty((0, 0), dtype=int)
    )
    temporary_npz = npz_path.with_suffix(".npz.tmp")
    with temporary_npz.open("wb") as handle:
        np.savez_compressed(
            handle,
            primary_pooled_confusion=primary_pooled,
            optimized_pooled_confusion=optimized_pooled,
            primary_accuracy=np.asarray(primary_accuracy, dtype=float),
            optimized_accuracy=np.asarray(optimized_accuracy, dtype=float),
        )
    temporary_npz.replace(npz_path)
    return json_path, csv_path, npz_path


def _print_best_session_results(records: Sequence[Dict[str, Any]]) -> None:
    """Print primary and sensitivity results for every available session."""
    print("\n" + "=" * 80)
    print("BEST RESULT BY SESSION")
    print("=" * 80)
    if not records:
        print("No completed or previously saved session results are available.")
        return

    for index, record in enumerate(records, start=1):
        print(f"{index}. {record['session']} [{record['status']}]")
        primary = record.get("primary")
        sensitivity = record.get("sensitivity_best")
        chance = record.get("chance_level")
        if not isinstance(primary, dict):
            print("   Primary result unavailable; the saved summary was not found.")
            print(f"   Results: {record['pickle_path']}")
            continue

        chance_text = (
            f"{float(chance):.4f}" if chance is not None else "unavailable"
        )
        print("   Primary OPM-matched analysis")
        print(f"     Feature: {primary.get('feature', 'unavailable')}")
        print(f"     Classifier: {primary.get('model', 'unavailable')}")
        print(
            "     Accuracy: "
            f"{float(primary.get('Accuracy', float('nan'))):.4f} | "
            "Macro F1: "
            f"{float(primary.get('Macro F1', float('nan'))):.4f} | "
            f"Chance: {chance_text}"
        )
        if isinstance(sensitivity, dict):
            print("   Secondary ExG sensitivity analysis")
            print(
                f"     {sensitivity.get('feature', 'unavailable')} + "
                f"{sensitivity.get('model', 'unavailable')} | "
                "Accuracy: "
                f"{float(sensitivity.get('Accuracy', float('nan'))):.4f}"
            )
        print(f"   Results: {record['pickle_path']}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Decode silent commands from the 500 Hz, 16-channel facial ExG "
            "headphone XDF using a configurable passband. "
            "Only silent markers (20+) are analyzed; fixation marker 11 is not a class."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=(
            "Directory recursively searched for LabRecorder .xdf files "
            "(default: DATA_DIR in the Spyder settings block)."
        ),
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=METADATA_DIR,
        help=(
            "Directory recursively searched for *_SSR_metadata.json files. "
            "Set METADATA_DIR=None in the Spyder settings block to search "
            "--data-dir instead."
        ),
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=None,
        help="Exact metadata JSON; valid only when one XDF is discovered.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help=(
            "Output directory for one .pkl result and one _summary.json file "
            "per XDF (default: RESULTS_DIR in the Spyder settings block)."
        ),
    )
    parser.add_argument(
        "--features",
        nargs="+",
        choices=VALID_FEATURES,
        default=list(FEATURES_TO_TEST),
        help="Per-trial features to evaluate.",
    )
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS)
    parser.add_argument(
        "--epoch-start", type=float, default=EPOCH_START_SECONDS
    )
    parser.add_argument(
        "--epoch-end",
        type=float,
        default=EPOCH_END_SECONDS,
        help="Defaults to the silent-command duration saved in metadata (1.5 s).",
    )
    parser.add_argument("--low-cut", type=float, default=LOW_CUT_HZ)
    parser.add_argument("--high-cut", type=float, default=HIGH_CUT_HZ)
    parser.add_argument(
        "--target-fs",
        type=float,
        default=TARGET_FS_HZ,
        help="Optional output sampling rate; native rate is retained by default.",
    )
    parser.add_argument(
        "--average-reference",
        action=argparse.BooleanOptionalAction,
        default=AVERAGE_REFERENCE,
        help=(
            "Apply common-average reference after filtering. This remains off "
            "by default for localized facial muscle activity."
        ),
    )
    cv_group = parser.add_mutually_exclusive_group()
    cv_group.add_argument(
        "--grouped-cv",
        dest="grouped_cv",
        action="store_true",
        help="Keep acquisition blocks separated between training and testing.",
    )
    cv_group.add_argument(
        "--random-cv",
        dest="grouped_cv",
        action="store_false",
        help="Use stratified random folds instead of acquisition-block grouped folds.",
    )
    parser.set_defaults(grouped_cv=GROUPED_CV)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=OVERWRITE_RESULTS,
        help="Replace result files that already exist (default: false).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=SESSION_LIMIT,
        help="Optional maximum number of XDF sessions to process.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    data_dir = args.data_dir.expanduser().resolve()
    metadata_dir = (
        data_dir
        if args.metadata_dir is None
        else args.metadata_dir.expanduser().resolve()
    )
    results_dir = args.results_dir.expanduser().resolve()

    if not data_dir.is_dir():
        print(f"[Fatal] Data directory does not exist: {data_dir}")
        return 2
    if args.cv_folds < 2:
        print("[Fatal] --cv-folds must be at least 2.")
        return 2
    if args.limit is not None and args.limit < 1:
        print("[Fatal] --limit must be positive.")
        return 2

    xdf_files = sorted(data_dir.rglob("*.xdf"))
    if args.limit is not None:
        xdf_files = xdf_files[: args.limit]
    if not xdf_files:
        print(f"[Fatal] No .xdf files found under: {data_dir}")
        return 2

    if args.metadata_file is not None:
        exact_metadata = args.metadata_file.expanduser().resolve()
        if len(xdf_files) != 1:
            print("[Fatal] --metadata-file requires exactly one discovered XDF.")
            return 2
        metadata_candidates = [exact_metadata]
    else:
        if not metadata_dir.is_dir():
            print(f"[Fatal] Metadata directory does not exist: {metadata_dir}")
            return 2
        metadata_candidates = sorted(metadata_dir.rglob("*_SSR_metadata.json"))

    results_dir.mkdir(parents=True, exist_ok=True)
    band_suffix = _result_band_suffix(args.low_cut, args.high_cut)
    print(f"Discovered {len(xdf_files)} facial ExG-headphone recording(s).")
    print(f"Data directory: {data_dir}")
    print(f"Metadata directory: {metadata_dir}")
    print(f"Results directory: {results_dir}")
    print(
        f"Each session saves: <XDF-name>{band_suffix}_silent_exg_"
        "opm_matched_results.pkl and its _summary.json"
    )
    print(f"Feature families to evaluate: {len(args.features)}")
    print(f"Analysis band: {args.low_cut:g}–{args.high_cut:g} Hz")
    print(
        "CV: "
        + (
            "acquisition-block grouped folds"
            if args.grouped_cv
            else "stratified random folds"
        )
    )

    completed = 0
    skipped = 0
    failed = 0
    session_best_records: list[Dict[str, Any]] = []

    for session_index, xdf_path in enumerate(xdf_files, start=1):
        print("\n" + "=" * 80)
        print(f"SESSION {session_index}/{len(xdf_files)}: {xdf_path.name}")
        print("=" * 80)
        try:
            metadata_path = _pair_metadata(xdf_path, metadata_candidates)
            output_name = (
                _safe_name(xdf_path.stem)
                + band_suffix
                + "_silent_exg_opm_matched_results.pkl"
            )
            output_path = results_dir / output_name

            if output_path.exists() and not args.overwrite:
                print(f"[Skip] Results already exist: {output_path}")
                summary_json_path = _summary_json_path(output_path)
                try:
                    regenerate_compact_json_summary(output_path)
                    print(f"[Updated] Compact JSON summary: {summary_json_path}")
                except Exception as exc:
                    print(
                        "[Warning] Could not rebuild compact JSON summary: "
                        f"{type(exc).__name__}: {exc}"
                    )
                existing_results = _load_existing_summary(
                    summary_json_path
                )
                if existing_results is None:
                    existing_results = {}
                session_best_records.append(
                    _session_best_record(
                        xdf_path,
                        output_path,
                        existing_results,
                        status="previously saved",
                    )
                )
                skipped += 1
                continue

            print(f"Metadata: {metadata_path}")
            session_results = run_exg_evaluation(
                file_path=xdf_path,
                metadata_path=metadata_path,
                features_to_test=args.features,
                cv_folds=args.cv_folds,
                epoch_tmin=args.epoch_start,
                epoch_tmax=args.epoch_end,
                low_cut=args.low_cut,
                high_cut=args.high_cut,
                target_fs=args.target_fs,
                average_reference=args.average_reference,
                grouped_cv=args.grouped_cv,
                random_state=args.random_state,
                results_save_path=output_path,
                verbose_features=False,
                print_final_summary=True,
            )
            session_best_records.append(
                _session_best_record(
                    xdf_path,
                    output_path,
                    session_results,
                    status="completed",
                )
            )
            completed += 1
        except Exception as exc:
            failed += 1
            print(f"\n[Failed] {xdf_path}: {type(exc).__name__}: {exc}")

    _print_best_session_results(session_best_records)
    try:
        group_paths = _save_group_summary(session_best_records, results_dir)
        print("Group outputs:")
        for path in group_paths:
            print(f"  {path}")
    except Exception as exc:
        print(
            "[Warning] Group summary was not created: "
            f"{type(exc).__name__}: {exc}"
        )
    print("\n" + "=" * 80)
    print(
        f"Finished: {completed} completed, {skipped} skipped, {failed} failed."
    )
    print(f"Results directory: {results_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
