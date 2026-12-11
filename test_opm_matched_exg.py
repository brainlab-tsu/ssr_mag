"""Small regression tests for the OPM-matched ExG analysis."""

from __future__ import annotations

import unittest

import numpy as np

from exg_decoding import build_classifiers, run_classifiers
from exg_evaluation import EXPECTED_COMMANDS, _silent_markers
from exg_feature_extraction import extract_features


class OpmMatchedExgTests(unittest.TestCase):
    def test_expected_classifier_count(self) -> None:
        classifiers = build_classifiers(random_state=42)
        self.assertEqual(len(classifiers), 26)
        self.assertIn("RidgeClassifier", classifiers)

    def test_covariance_exactly_matches_opm_definition(self) -> None:
        rng = np.random.default_rng(42)
        trial = rng.normal(size=(16, 750))
        observed = extract_features(
            trial,
            "covar",
            500.0,
            low_frequency=1.0,
            high_frequency=50.0,
        )
        covariance = np.cov(trial, rowvar=True, ddof=1)
        expected = covariance[np.triu_indices(16, k=1)]
        self.assertEqual(observed.shape, (120,))
        np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)

    def test_exact_command_corpus_is_required(self) -> None:
        marker_mapping = {
            f"silent_{command}": 20 + index
            for index, command in enumerate(EXPECTED_COMMANDS)
        }
        marker_mapping.update({"baseline": 10, "fixation": 11})
        commands, code_to_command = _silent_markers(
            {
                "commands": list(EXPECTED_COMMANDS),
                "ssr_marker_mapping": marker_mapping,
            }
        )
        self.assertEqual(tuple(commands), EXPECTED_COMMANDS)
        self.assertEqual(len(code_to_command), 12)

    def test_ridge_completes_all_eight_folds(self) -> None:
        rng = np.random.default_rng(42)
        labels = np.repeat(np.arange(12), 8)
        features = rng.normal(size=(labels.size, 120))
        classifiers = build_classifiers(model_names=["RidgeClassifier"])
        summaries, matrices = run_classifiers(
            features,
            labels,
            n_splits=8,
            random_state=42,
            classifiers=classifiers,
        )
        result = summaries["RidgeClassifier"]
        self.assertEqual(result["Successful Folds"], 8.0)
        self.assertEqual(result["Failed Folds"], 0.0)
        self.assertEqual(result["Prediction Coverage"], 1.0)
        self.assertEqual(matrices["RidgeClassifier"].shape, (12, 12))


if __name__ == "__main__":
    unittest.main()
