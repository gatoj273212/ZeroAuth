"""
Unit Tests for Dataset Preprocessing Module
===========================================
Tests data validation, missing value handling, invalid timing constraints,
deduplication, outlier handling, session-based splitting, and feature scaling.
"""

import json
import tempfile
import unittest
from pathlib import Path

from ml.preprocessing import (
    KeystrokePreprocessor,
    KeystrokeFeatureScaler,
    PreprocessingReport,
    run_full_preprocessing_pipeline,
    MIN_FEASIBLE_DWELL_SECONDS,
    MAX_FEASIBLE_DWELL_SECONDS
)
from ml.feature_extraction import CORE_BEHAVIOURAL_FEATURES


class TestDatasetPreprocessing(unittest.TestCase):
    """Test suite for KeystrokePreprocessor."""

    def setUp(self):
        self.preprocessor = KeystrokePreprocessor(max_latency=10.0, clip_extreme_outliers=True)

    def test_discover_columns_adaptive(self):
        """Verifies column discovery adapts dynamically to column naming conventions."""
        headers_cmu = ["subject", "sessionIndex", "rep", "H.period", "DD.period.t", "UD.period.t"]
        col_map = self.preprocessor.discover_columns(headers_cmu)
        self.assertIn("subject", col_map["metadata"])
        self.assertIn("sessionIndex", col_map["metadata"])
        self.assertIn("H.period", col_map["dwell"])
        self.assertIn("DD.period.t", col_map["key_pair"])
        self.assertIn("UD.period.t", col_map["flight"])

        # Alternate naming scheme
        headers_custom = ["userId", "session", "key_hold_a", "flight_a_b", "down_down_a_b"]
        col_map_custom = self.preprocessor.discover_columns(headers_custom)
        self.assertIn("userId", col_map_custom["metadata"])
        self.assertIn("key_hold_a", col_map_custom["dwell"])
        self.assertIn("flight_a_b", col_map_custom["flight"])
        self.assertIn("down_down_a_b", col_map_custom["key_pair"])

    def test_missing_value_handling(self):
        """Verifies detection and rejection of samples containing missing/empty/NaN values."""
        dwell_cols = ["H.a"]
        flight_cols = ["UD.a.b"]
        key_pair_cols = ["DD.a.b"]

        # Missing None value
        row_none = {"subject": "s001", "H.a": None, "UD.a.b": 0.1, "DD.a.b": 0.2}
        cleaned, reason = self.preprocessor.validate_and_clean_sample(
            row_none, dwell_cols, flight_cols, key_pair_cols
        )
        self.assertIsNone(cleaned)
        self.assertIn("Missing value", reason)

        # Empty string
        row_empty = {"subject": "s001", "H.a": 0.1, "UD.a.b": "", "DD.a.b": 0.2}
        cleaned, reason = self.preprocessor.validate_and_clean_sample(
            row_empty, dwell_cols, flight_cols, key_pair_cols
        )
        self.assertIsNone(cleaned)
        self.assertIn("Missing value", reason)

        # NaN float value
        row_nan = {"subject": "s001", "H.a": 0.1, "UD.a.b": 0.1, "DD.a.b": float("nan")}
        cleaned, reason = self.preprocessor.validate_and_clean_sample(
            row_nan, dwell_cols, flight_cols, key_pair_cols
        )
        self.assertIsNone(cleaned)
        self.assertIn("NaN/Inf value", reason)

    def test_invalid_timing_handling(self):
        """Verifies rejection of unphysical dwell times and down-down latencies."""
        dwell_cols = ["H.a"]
        flight_cols = ["UD.a.b"]
        key_pair_cols = ["DD.a.b"]

        # Zero or negative dwell time (physically impossible)
        row_zero_dwell = {"H.a": 0.0, "UD.a.b": 0.1, "DD.a.b": 0.1}
        cleaned, reason = self.preprocessor.validate_and_clean_sample(
            row_zero_dwell, dwell_cols, flight_cols, key_pair_cols
        )
        self.assertIsNone(cleaned)
        self.assertIn("Invalid dwell time", reason)

        # Zero or negative down-down latency in sequential typing
        row_neg_dd = {"H.a": 0.09, "UD.a.b": -0.15, "DD.a.b": -0.06}
        cleaned, reason = self.preprocessor.validate_and_clean_sample(
            row_neg_dd, dwell_cols, flight_cols, key_pair_cols
        )
        self.assertIsNone(cleaned)
        self.assertIn("Invalid down-to-down latency", reason)

    def test_rollover_preservation(self):
        """Verifies that negative flight times (legitimate touch typing) are accepted and preserved."""
        dwell_cols = ["H.a"]
        flight_cols = ["UD.a.b"]
        key_pair_cols = ["DD.a.b"]

        # Valid rollover: H=0.10, UD=-0.04 -> DD = 0.06 > 0
        row_rollover = {"subject": "s002", "H.a": 0.10, "UD.a.b": -0.04, "DD.a.b": 0.06}
        cleaned, reason = self.preprocessor.validate_and_clean_sample(
            row_rollover, dwell_cols, flight_cols, key_pair_cols
        )
        self.assertIsNotNone(cleaned)
        self.assertIsNone(reason)
        self.assertEqual(cleaned["UD.a.b"], -0.04)

    def test_duplicate_removal(self):
        """Verifies that exact duplicate timing vectors are removed."""
        sample_a = {"subject": "s002", "sessionIndex": 1, "rep": 1, "H.a": 0.10, "UD.a.b": 0.15, "DD.a.b": 0.25}
        sample_b = {"subject": "s002", "sessionIndex": 1, "rep": 2, "H.a": 0.10, "UD.a.b": 0.15, "DD.a.b": 0.25}  # Duplicate
        sample_c = {"subject": "s002", "sessionIndex": 1, "rep": 3, "H.a": 0.11, "UD.a.b": 0.14, "DD.a.b": 0.25}  # Different

        cleaned = self.preprocessor.clean_dataset([sample_a, sample_b, sample_c])
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(self.preprocessor.report.duplicate_samples_count, 1)

    def test_outlier_handling_and_clipping(self):
        """Verifies that extreme outlier pauses are clipped to physiological bound without dropping legitimate sample."""
        dwell_cols = ["H.a"]
        flight_cols = ["UD.a.b"]
        key_pair_cols = ["DD.a.b"]

        # Latency of 25.0s with max_latency=10.0s
        row_extreme = {"subject": "s002", "H.a": 0.10, "UD.a.b": 24.9, "DD.a.b": 25.0}
        cleaned, reason = self.preprocessor.validate_and_clean_sample(
            row_extreme, dwell_cols, flight_cols, key_pair_cols
        )
        self.assertIsNotNone(cleaned)
        self.assertEqual(cleaned["DD.a.b"], 10.0)
        self.assertEqual(cleaned["UD.a.b"], 10.0)
        self.assertEqual(self.preprocessor.report.outliers_detected_count, 2)

    def test_session_based_splitting(self):
        """Verifies strict session-based split: Sessions 1-4 to Train, Sessions 5-8 to Test."""
        records = [
            {"subject": "s002", "sessionIndex": s, "rep": r}
            for s in range(1, 9)
            for r in range(1, 5)
        ]
        train_set, test_set = self.preprocessor.split_by_session(records)

        train_sessions = {r["sessionIndex"] for r in train_set}
        test_sessions = {r["sessionIndex"] for r in test_set}

        self.assertEqual(train_sessions, {1, 2, 3, 4})
        self.assertEqual(test_sessions, {5, 6, 7, 8})
        self.assertEqual(len(train_sessions.intersection(test_sessions)), 0)
        self.assertEqual(len(train_set), 16)
        self.assertEqual(len(test_set), 16)


class TestKeystrokeFeatureScaler(unittest.TestCase):
    """Test suite for KeystrokeFeatureScaler."""

    def test_scaler_fit_transform_and_persistence(self):
        """Tests that scaler fits exclusively on training samples and persists to JSON."""
        train_data = [
            {"feat1": 1.0, "feat2": 10.0},
            {"feat1": 3.0, "feat2": 20.0},
            {"feat1": 5.0, "feat2": 30.0},
        ]
        test_data = [
            {"feat1": 3.0, "feat2": 20.0},
            {"feat1": 7.0, "feat2": 40.0},
        ]

        scaler = KeystrokeFeatureScaler(feature_keys=["feat1", "feat2"])
        scaler.fit(train_data)

        # Means: feat1=3.0, feat2=20.0
        self.assertAlmostEqual(scaler.means["feat1"], 3.0)
        self.assertAlmostEqual(scaler.means["feat2"], 20.0)

        # Transform train
        scaled_train = scaler.transform(train_data)
        self.assertAlmostEqual(scaled_train[1]["feat1"], 0.0)
        self.assertAlmostEqual(scaled_train[1]["feat2"], 0.0)

        # Transform test
        scaled_test = scaler.transform(test_data)
        self.assertAlmostEqual(scaled_test[0]["feat1"], 0.0)
        self.assertGreater(scaled_test[1]["feat1"], 0.0)

        # Serialization to temporary file
        with tempfile.TemporaryDirectory() as tmpdir:
            scaler_path = Path(tmpdir) / "test_scaler.json"
            scaler.save(scaler_path)
            self.assertTrue(scaler_path.exists())

            loaded_scaler = KeystrokeFeatureScaler.load(scaler_path)
            self.assertTrue(loaded_scaler.is_fitted)
            self.assertEqual(loaded_scaler.means, scaler.means)
            self.assertEqual(loaded_scaler.stds, scaler.stds)

            # Test single sample transform
            single_transformed = loaded_scaler.transform_single({"feat1": 3.0, "feat2": 20.0})
            self.assertAlmostEqual(single_transformed["feat1"], 0.0)
            self.assertAlmostEqual(single_transformed["feat2"], 0.0)


class TestFullPreprocessingPipeline(unittest.TestCase):
    """End-to-end integration test of Stage 3 preprocessing pipeline."""

    def test_pipeline_execution_and_file_generation(self):
        """Verifies that run_full_preprocessing_pipeline generates all required dataset files."""
        base_dir = Path(__file__).resolve().parent.parent
        raw = base_dir / "dataset" / "raw" / "DSL-StrongPasswordData.csv"
        if not raw.is_file():
            self.skipTest("CMU integration data absent. Run python -m ml.dataset_loader.")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        processed_dir = Path(temp.name)
        run_full_preprocessing_pipeline(raw_dataset_path=raw, processed_dir=processed_dir)

        # Verify output files exist and are populated
        all_features_file = processed_dir / "cmu_features_all.csv"
        train_features_file = processed_dir / "cmu_train_features.csv"
        test_features_file = processed_dir / "cmu_test_features.csv"
        summary_file = processed_dir / "preprocessing_summary.json"
        descriptions_file = processed_dir / "feature_descriptions.json"
        scaler_file = processed_dir / "keystroke_scaler.json"

        self.assertTrue(all_features_file.exists(), "cmu_features_all.csv missing")
        self.assertTrue(train_features_file.exists(), "cmu_train_features.csv missing")
        self.assertTrue(test_features_file.exists(), "cmu_test_features.csv missing")
        self.assertTrue(summary_file.exists(), "preprocessing_summary.json missing")
        self.assertTrue(descriptions_file.exists(), "feature_descriptions.json missing")
        self.assertTrue(scaler_file.exists(), "keystroke_scaler.json missing")

        # Verify record counts
        with open(summary_file, "r", encoding="utf-8") as f:
            summary = json.load(f)

        self.assertEqual(summary["raw_sample_count"], 20400)
        self.assertEqual(summary["cleaned_sample_count"], 20400)
        self.assertEqual(summary["train_samples_count"], 10200)
        self.assertEqual(summary["test_samples_count"], 10200)
        self.assertEqual(summary["num_features_extracted"], 23)
        self.assertEqual(summary["missing_values_count"], 0)
        self.assertEqual(summary["invalid_timing_count"], 0)


if __name__ == "__main__":
    unittest.main()
