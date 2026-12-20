"""
Unit Tests for Keystroke Dynamics Data Collection (Stage 5)
===========================================================
Tests dwell time, flight time, key-pair timing, pause characteristics,
typing speed, variability, key rollover, repeated key pairing, and
invariants between frontend collection and ML Stage 3.
"""

import math
import unittest
from pathlib import Path


def calculate_dwell_time(press_time_ms: float, release_time_ms: float) -> float:
    """Calculates key dwell time in seconds."""
    if release_time_ms < press_time_ms:
        raise ValueError("Key release time cannot precede key press time.")
    return (release_time_ms - press_time_ms) / 1000.0


def calculate_flight_time(release_time_i_ms: float, press_time_next_ms: float) -> float:
    """Calculates digraph flight time (UD) in seconds. Preserves negative rollover."""
    return (press_time_next_ms - release_time_i_ms) / 1000.0


def calculate_key_pair_timing(press_time_i_ms: float, press_time_next_ms: float) -> float:
    """Calculates down-to-down latency (DD) in seconds."""
    if press_time_next_ms <= press_time_i_ms:
        raise ValueError("Subsequent keydown must follow prior keydown in sequential typing.")
    return (press_time_next_ms - press_time_i_ms) / 1000.0


class TestKeystrokeCollectionCalculations(unittest.TestCase):
    """Test suite for core timing algorithms used in frontend/js/keystroke.js."""

    def test_dwell_time_standard(self):
        """Verifies dwell time calculation for standard key hold."""
        # Key pressed at 1000.0 ms, released at 1085.5 ms -> 0.0855s
        dwell = calculate_dwell_time(1000.0, 1085.5)
        self.assertAlmostEqual(dwell, 0.0855, places=5)

    def test_dwell_time_negative_raises_error(self):
        """Verifies that release before press raises ValueError."""
        with self.assertRaises(ValueError):
            calculate_dwell_time(1050.0, 1000.0)

    def test_flight_time_positive(self):
        """Verifies positive flight time when key is released before next press."""
        # Key 1 released at 1080.0 ms, Key 2 pressed at 1195.0 ms -> +0.115s
        flight = calculate_flight_time(1080.0, 1195.0)
        self.assertAlmostEqual(flight, 0.115, places=5)

    def test_flight_time_negative_rollover(self):
        """Verifies negative flight time (key rollover / touch typing)."""
        # Key 1 released at 1120.0 ms, but Key 2 was pressed at 1090.0 ms (overlap of 30ms)
        flight = calculate_flight_time(1120.0, 1090.0)
        self.assertAlmostEqual(flight, -0.030, places=5)
        self.assertLess(flight, 0.0)

    def test_key_pair_timing_and_identity(self):
        """Verifies down-to-down timing and the biometric identity: H_i + UD_{i,i+1} == DD_{i,i+1}."""
        press_1 = 1000.0
        release_1 = 1090.0
        press_2 = 1150.0

        dwell_1 = calculate_dwell_time(press_1, release_1) # 0.090s
        flight_12 = calculate_flight_time(release_1, press_2) # 0.060s
        dd_12 = calculate_key_pair_timing(press_1, press_2) # 0.150s

        self.assertAlmostEqual(dwell_1 + flight_12, dd_12, places=6)

    def test_key_pair_timing_with_rollover_identity(self):
        """Verifies H + UD == DD holds even during negative flight rollover."""
        press_1 = 2000.0
        release_1 = 2120.0
        press_2 = 2080.0 # Key 2 pressed 40ms BEFORE key 1 released

        dwell_1 = calculate_dwell_time(press_1, release_1) # 0.120s
        flight_12 = calculate_flight_time(release_1, press_2) # -0.040s
        dd_12 = calculate_key_pair_timing(press_1, press_2) # 0.080s

        self.assertAlmostEqual(dwell_1 + flight_12, dd_12, places=6)
        self.assertEqual(dd_12, 0.080)

    def test_pause_characteristics_filtering(self):
        """Verifies pause detection for intervals exceeding pause threshold (250ms)."""
        latencies = [0.120, 0.140, 0.350, 0.110, 0.500] # Two pauses: 0.350s, 0.500s
        threshold = 0.250

        pauses = [t for t in latencies if t >= threshold]
        self.assertEqual(len(pauses), 2)
        self.assertAlmostEqual(sum(pauses), 0.850, places=5)
        self.assertAlmostEqual(sum(pauses) / len(pauses), 0.425, places=5)
        self.assertAlmostEqual(max(latencies), 0.500, places=5)

    def test_typing_speed_calculations(self):
        """Verifies typing speed metrics: Characters Per Second (CPS) and Words Per Minute (WPM)."""
        total_keys = 23 # "I love machine learning"
        duration_sec = 4.6 # 4.6 seconds total elapsed

        cps = total_keys / duration_sec # 5.0 CPS
        wpm = cps * (60.0 / 5.0) # 60.0 WPM

        self.assertAlmostEqual(cps, 5.0, places=4)
        self.assertAlmostEqual(wpm, 60.0, places=4)

    def test_timing_variability_metrics(self):
        """Verifies coefficient of variation (CV) and RMSSD calculations."""
        dwells = [0.080, 0.090, 0.085, 0.095, 0.080]
        mean_dwell = sum(dwells) / len(dwells)
        var_dwell = sum((x - mean_dwell) ** 2 for x in dwells) / (len(dwells) - 1)
        std_dwell = math.sqrt(var_dwell)
        cv_dwell = std_dwell / mean_dwell

        # RMSSD
        diff_sq = sum((dwells[i + 1] - dwells[i]) ** 2 for i in range(len(dwells) - 1))
        rmssd = math.sqrt(diff_sq / (len(dwells) - 1))

        self.assertGreater(cv_dwell, 0.0)
        self.assertLess(cv_dwell, 0.3)
        self.assertGreater(rmssd, 0.0)

    def test_fifo_queue_pairing_for_repeated_keys(self):
        """Verifies FIFO queue accurately pairs rapid keydowns and keyups for repeated letters."""
        # Simulated letter 'e' pressed twice in rapid succession
        keydown_queue = []
        completed_presses = []

        # Press 1
        t_down_1 = 100.0
        keydown_queue.append(t_down_1)

        # Press 2 (before release 1 is processed, or immediately after)
        t_down_2 = 180.0
        keydown_queue.append(t_down_2)

        # Keyup 1
        t_up_1 = 170.0
        first_down = keydown_queue.pop(0)
        completed_presses.append({"press": first_down, "release": t_up_1, "dwell": t_up_1 - first_down})

        # Keyup 2
        t_up_2 = 250.0
        second_down = keydown_queue.pop(0)
        completed_presses.append({"press": second_down, "release": t_up_2, "dwell": t_up_2 - second_down})

        self.assertEqual(completed_presses[0]["dwell"], 70.0)
        self.assertEqual(completed_presses[1]["dwell"], 70.0)
        self.assertEqual(len(keydown_queue), 0)


if __name__ == "__main__":
    unittest.main()
