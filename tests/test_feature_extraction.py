"""
Unit Tests for Behavioural Feature Extraction Module
====================================================
Tests the 8 core behavioural keystroke features across synthetic,
benchmark (CMU), and live interaction streams.
"""

import math
import unittest
from pathlib import Path

from ml.feature_extraction import (
    BehaviouralFeatureExtractor,
    CORE_BEHAVIOURAL_FEATURES,
    DEFAULT_PAUSE_THRESHOLD_SECONDS,
    TASK_CMU_BENCHMARK,
    TASK_ZEROAUTH_LIVE,
    validate_task_compatibility
)


class TestBehaviouralFeatureExtractor(unittest.TestCase):
    """Test suite for BehaviouralFeatureExtractor."""

    def setUp(self):
        self.extractor = BehaviouralFeatureExtractor(pause_threshold_seconds=0.250)

    def test_core_features_list_integrity(self):
        """Verifies that CORE_BEHAVIOURAL_FEATURES contains all expected metrics."""
        expected_subset = [
            "mean_dwell_time", "std_dwell_time",
            "mean_flight_time", "std_flight_time",
            "mean_key_pair_timing", "std_key_pair_timing",
            "cv_dwell_time", "cv_flight_time", "cv_key_pair_timing",
            "rmssd_dwell_time", "rmssd_flight_time",
            "pause_count", "pause_ratio", "mean_pause_duration", "max_pause_duration", "total_pause_duration",
            "typing_speed_cps", "typing_speed_wpm", "total_duration",
            "dwell_to_flight_ratio", "dwell_to_latency_ratio", "rollover_ratio", "fluidity_index"
        ]
        for feat in expected_subset:
            self.assertIn(feat, CORE_BEHAVIOURAL_FEATURES)

    def test_extract_from_known_timings(self):
        """Tests extraction from known timing vectors with exact mathematical expectations."""
        # 4 keys pressed: dwells = [0.10, 0.12, 0.08, 0.10]
        # 3 transitions: flights = [0.15, 0.20, -0.02] (one negative rollover)
        # key_pairs (DD): [0.25, 0.32, 0.06]
        dwells = [0.10, 0.12, 0.08, 0.10]
        flights = [0.15, 0.20, -0.02]
        key_pairs = [0.25, 0.32, 0.06]

        feats = self.extractor.extract_from_timings(
            dwell_times=dwells,
            flight_times=flights,
            key_pair_timings=key_pairs
        )

        # 1. Mean dwell time
        self.assertAlmostEqual(feats["mean_dwell_time"], 0.10, places=4)
        # 2. Std dwell time (sample std of [0.10, 0.12, 0.08, 0.10] = 0.01633)
        self.assertAlmostEqual(feats["std_dwell_time"], 0.01633, places=4)
        # 3. Mean flight time: (0.15 + 0.20 - 0.02) / 3 = 0.11
        self.assertAlmostEqual(feats["mean_flight_time"], 0.11, places=4)
        # 5. Mean key-pair timing: (0.25 + 0.32 + 0.06) / 3 = 0.21
        self.assertAlmostEqual(feats["mean_key_pair_timing"], 0.21, places=4)
        # 6. Timing variability (CV dwell = 0.01633 / 0.10 = 0.1633)
        self.assertAlmostEqual(feats["cv_dwell_time"], 0.1633, places=3)
        # 7. Pause characteristics: pause threshold = 0.250s
        # Key pairs >= 0.25: [0.25, 0.32] -> count = 2
        self.assertEqual(feats["pause_count"], 2.0)
        self.assertAlmostEqual(feats["pause_ratio"], 2 / 3, places=4)
        self.assertAlmostEqual(feats["max_pause_duration"], 0.32, places=4)
        # 8. Overall typing rhythm: rollover ratio: 1 negative out of 3 flights = 1/3
        self.assertAlmostEqual(feats["rollover_ratio"], 1 / 3, places=4)

    def test_rollover_preservation_negative_flight(self):
        """Verifies that negative flight times (touch typing key overlap) are preserved and measured."""
        dwells = [0.10, 0.10, 0.10]
        flights = [-0.03, -0.05]  # Two overlaps
        feats = self.extractor.extract_from_timings(dwells, flights)
        self.assertEqual(feats["rollover_ratio"], 1.0)
        self.assertLess(feats["mean_flight_time"], 0.0)

    def test_extract_from_cmu_row(self):
        """Tests extraction from a realistic CMU benchmark CSV row."""
        cmu_row = {
            "subject": "s002",
            "sessionIndex": 1,
            "rep": 1,
            "H.period": 0.1491,
            "DD.period.t": 0.3979,
            "UD.period.t": 0.2488,
            "H.t": 0.1069,
            "DD.t.i": 0.1674,
            "UD.t.i": 0.0605,
            "H.i": 0.1169,
            "DD.i.e": 0.2212,
            "UD.i.e": 0.1043,
            "H.e": 0.1417,
            "DD.e.five": 1.1885,
            "UD.e.five": 1.0468,
            "H.five": 0.1146,
            "DD.five.Shift.r": 1.6055,
            "UD.five.Shift.r": 1.4909,
            "H.Shift.r": 0.1067,
            "DD.Shift.r.o": 0.7590,
            "UD.Shift.r.o": 0.6523,
            "H.o": 0.1016,
            "DD.o.a": 0.2136,
            "UD.o.a": 0.1120,
            "H.a": 0.1349,
            "DD.a.n": 0.1484,
            "UD.a.n": 0.0135,
            "H.n": 0.0932,
            "DD.n.l": 0.3515,
            "UD.n.l": 0.2583,
            "H.l": 0.1338,
            "DD.l.Return": 0.3509,
            "UD.l.Return": 0.2171,
            "H.Return": 0.0742
        }
        feats = self.extractor.extract_from_cmu_row(cmu_row)
        self.assertIn("mean_dwell_time", feats)
        self.assertIn("mean_flight_time", feats)
        self.assertIn("mean_key_pair_timing", feats)
        self.assertIn("typing_speed_cps", feats)
        self.assertGreater(feats["mean_dwell_time"], 0.0)
        self.assertGreater(feats["typing_speed_cps"], 0.0)
        self.assertGreater(feats["total_duration"], 0.0)

    def test_extract_from_live_discrete_events(self):
        """Tests live extraction from stream of browser keydown / keyup events."""
        # Simulated typing of "Zero"
        # Z: down @ 0.0, up @ 0.08
        # e: down @ 0.12, up @ 0.19
        # r: down @ 0.22, up @ 0.30
        # o: down @ 0.28 (rollover before r release!), up @ 0.36
        events = [
            {"key": "Z", "event_type": "keydown", "timestamp": 100.00},
            {"key": "Z", "event_type": "keyup", "timestamp": 100.08},
            {"key": "e", "event_type": "keydown", "timestamp": 100.12},
            {"key": "e", "event_type": "keyup", "timestamp": 100.19},
            {"key": "r", "event_type": "keydown", "timestamp": 100.22},
            {"key": "o", "event_type": "keydown", "timestamp": 100.28},  # rollover
            {"key": "r", "event_type": "keyup", "timestamp": 100.30},
            {"key": "o", "event_type": "keyup", "timestamp": 100.36},
        ]
        res = self.extractor.extract_from_raw_events(events, expected_text="Zero")
        self.assertTrue(res["is_complete"])
        self.assertEqual(res["typed_text"], "Zero")
        self.assertEqual(len(res["raw_dwells"]), 4)
        self.assertEqual(len(res["raw_flights"]), 3)
        # Check rollover between 'r' and 'o'
        # r release: 100.30, o press: 100.28 -> flight = -0.02
        self.assertAlmostEqual(res["raw_flights"][2], -0.02, places=4)
        self.assertGreater(res["features"]["rollover_ratio"], 0.0)

    def test_extract_from_live_paired_records(self):
        """Tests live extraction from pre-paired press/release timestamps."""
        phrase = "I love machine learning"
        t = 0.0
        records = []
        for ch in phrase:
            records.append({
                "key": ch,
                "press_time": t,
                "release_time": t + 0.080
            })
            t += 0.140

        res = self.extractor.extract_from_raw_events(records, expected_text=phrase)
        self.assertTrue(res["is_complete"])
        self.assertEqual(res["total_keys"], len(phrase))
        self.assertAlmostEqual(res["features"]["mean_dwell_time"], 0.080, places=4)
        self.assertAlmostEqual(res["features"]["mean_key_pair_timing"], 0.140, places=4)

    def test_insufficient_events_raises_error(self):
        """Verifies error raised when fewer than 2 keystrokes are provided."""
        single_event = [{"key": "a", "press_time": 1.0, "release_time": 1.1}]
        with self.assertRaises(ValueError):
            self.extractor.extract_from_raw_events(single_event)

    def test_task_compatibility_enforcement(self):
        """Verifies architectural rule: CMU fixed password cannot authenticate live phrase."""
        is_compat, rationale = validate_task_compatibility(
            TASK_CMU_BENCHMARK,
            TASK_ZEROAUTH_LIVE
        )
        self.assertFalse(is_compat)
        self.assertIn("TASK INCOMPATIBILITY ALERT", rationale)
        self.assertIn("tie5Roanl", rationale)
        self.assertIn("machine learning", rationale)

        # Same task is compatible
        is_same_compat, _ = validate_task_compatibility(TASK_CMU_BENCHMARK, TASK_CMU_BENCHMARK)
        self.assertTrue(is_same_compat)


if __name__ == "__main__":
    unittest.main()
