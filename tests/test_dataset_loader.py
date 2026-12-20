"""
Unit Tests: CMU Keystroke Benchmark Dataset Loader
==================================================
Validates that ml.dataset_loader can read actual downloaded benchmark files,
confirming integrity, dimensions, column definitions, and no-overwrite guarantees.
"""

import unittest
from pathlib import Path
from ml.dataset_loader import (
    CMUKeystrokeDataset,
    download_cmu_dataset,
    get_default_raw_dataset_path,
    EXPECTED_SUBJECT_COUNT,
    EXPECTED_TOTAL_RECORDS,
    EXPECTED_SESSIONS_PER_SUBJECT,
    EXPECTED_REPS_PER_SESSION,
    ALL_EXPECTED_COLUMNS,
    HOLD_COLUMNS,
    DD_COLUMNS,
    UD_COLUMNS,
)


class TestCMUKeystrokeDatasetLoader(unittest.TestCase):
    """Test suite for validating actual downloaded CMU benchmark dataset."""

    @classmethod
    def setUpClass(cls):
        """Ensure dataset is present and load records once for test efficiency."""
        cls.dataset_path = get_default_raw_dataset_path()
        cls.dataset = CMUKeystrokeDataset(cls.dataset_path)
        if not cls.dataset_path.is_file():
            raise unittest.SkipTest("CMU integration data absent. Run python -m ml.dataset_loader.")
        cls.records = cls.dataset.load()
        cls.summary = cls.dataset.inspect_and_summarize()

    def test_file_exists_and_non_empty(self):
        """Verifies raw CSV exists and has realistic file size (> 4 MB)."""
        self.assertTrue(self.dataset_path.exists())
        file_size = self.dataset_path.stat().st_size
        self.assertGreater(file_size, 4_000_000, "Authentic CMU CSV should be > 4 MB.")

    def test_column_names_and_count(self):
        """Verifies exactly 34 columns with correct names and order."""
        self.assertEqual(len(self.dataset.headers), 34)
        self.assertEqual(self.dataset.headers, ALL_EXPECTED_COLUMNS)

    def test_total_record_count(self):
        """Verifies exactly 20,400 data records (excluding header)."""
        self.assertEqual(len(self.records), EXPECTED_TOTAL_RECORDS)
        self.assertEqual(self.summary["total_typing_samples"], EXPECTED_TOTAL_RECORDS)

    def test_participant_and_session_distribution(self):
        """Verifies 51 subjects, 8 sessions per subject, and 50 reps per session."""
        self.assertEqual(self.summary["number_of_participants"], EXPECTED_SUBJECT_COUNT)
        self.assertEqual(self.summary["number_of_sessions"], EXPECTED_SESSIONS_PER_SUBJECT)

        subject_reps = {}
        subject_sessions = {}
        for r in self.records:
            s = r["subject"]
            sess = r["sessionIndex"]
            subject_reps[s] = subject_reps.get(s, 0) + 1
            if s not in subject_sessions:
                subject_sessions[s] = set()
            subject_sessions[s].add(sess)

        for s, rep_count in subject_reps.items():
            self.assertEqual(
                rep_count,
                EXPECTED_SESSIONS_PER_SUBJECT * EXPECTED_REPS_PER_SESSION,
                f"Subject {s} must have exactly 400 repetitions."
            )
            self.assertEqual(
                len(subject_sessions[s]),
                EXPECTED_SESSIONS_PER_SUBJECT,
                f"Subject {s} must have participated in all 8 sessions."
            )

    def test_timing_fields_categorization(self):
        """Verifies breakdown: 11 Hold times, 10 DD digraphs, 10 UD flight times."""
        self.assertEqual(len(HOLD_COLUMNS), 11)
        self.assertEqual(len(DD_COLUMNS), 10)
        self.assertEqual(len(UD_COLUMNS), 10)
        self.assertEqual(len(HOLD_COLUMNS) + len(DD_COLUMNS) + len(UD_COLUMNS), 31)

    def test_no_missing_or_null_values(self):
        """Verifies zero missing, null, or empty timing records."""
        self.assertEqual(self.summary["missing_or_null_values"], 0)

    def test_hold_times_strictly_positive(self):
        """Verifies that all key hold (dwell) durations are positive floats."""
        for r in self.records:
            for hold_col in HOLD_COLUMNS:
                val = r[hold_col]
                self.assertIsNotNone(val)
                self.assertGreater(val, 0.0, f"Hold time {hold_col} must be positive, got {val}")

    def test_mathematical_timing_consistency(self):
        """Verifies relationship: Hold(key1) + Flight(key1->key2) == Latency(key1->key2)."""
        # Test sample on period -> t
        for r in self.records[:100]:
            h = r["H.period"]
            ud = r["UD.period.t"]
            dd = r["DD.period.t"]
            self.assertAlmostEqual(h + ud, dd, places=4)

    def test_never_overwrite_existing_file(self):
        """Verifies Rule 8: download_cmu_dataset refuses to overwrite existing file without force."""
        mtime_before = self.dataset_path.stat().st_mtime
        download_cmu_dataset(self.dataset_path, force_download=False)
        mtime_after = self.dataset_path.stat().st_mtime
        self.assertEqual(mtime_before, mtime_after, "Existing authentic dataset must not be overwritten.")


if __name__ == "__main__":
    unittest.main()
