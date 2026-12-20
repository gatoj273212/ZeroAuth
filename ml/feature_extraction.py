"""
ZeroAuth Machine Learning Module: Behavioural Feature Extraction
================================================================
Extracts robust, biologically grounded keystroke dynamics features from both
benchmark datasets (CMU fixed-password task) and live user interaction streams
(e.g., "I love machine learning" enrollment/authentication phrase).

Architectural Invariant Reminders:
- Operates strictly on the local client device.
- Never transmits raw keystroke data or feature vectors to the backend server.
- Uses mathematically consistent feature definitions across training and live inference.
- Implements both text-independent macro-behavioural features and text-specific timings.
- Supports both pure Python (standard library) and NumPy/Pandas if available.

Supported Behavioural Feature Categories (8 Core Aspects):
1. Mean dwell time: Average duration keys are held down (KeyDown -> KeyUp).
2. Standard deviation of dwell time: Dispersion of key hold durations.
3. Mean flight time: Average latency between key release and next key press (KeyUp -> KeyDown).
4. Standard deviation of flight time: Dispersion of flight latencies.
5. Mean key-pair timing: Average down-to-down latency (KeyDown -> KeyDown).
6. Timing variability: Normalised dispersion (CV dwell, CV DD, RMSSD dwell, RMSSD flight).
7. Pause characteristics: Hesitation metrics (count, ratio, mean duration, max duration).
8. Overall typing rhythm: Cadence (CPS, WPM, total duration, dwell/flight ratio, rollover ratio).
"""

import math
import statistics
from typing import Dict, List, Optional, Tuple, Any, Union


# Default hesitation pause threshold in seconds (250 ms is standard in keystroke dynamics literature)
DEFAULT_PAUSE_THRESHOLD_SECONDS = 0.250

# Core 8 Behavioural Feature Names (Macro-behavioural feature vector)
CORE_BEHAVIOURAL_FEATURES = [
    # 1 & 2: Dwell Time Metrics
    "mean_dwell_time",
    "std_dwell_time",
    
    # 3 & 4: Flight Time Metrics
    "mean_flight_time",
    "std_flight_time",
    
    # 5: Key-Pair Timing Metrics
    "mean_key_pair_timing",
    "std_key_pair_timing",
    
    # 6: Timing Variability Metrics
    "cv_dwell_time",
    "cv_flight_time",
    "cv_key_pair_timing",
    "rmssd_dwell_time",
    "rmssd_flight_time",
    
    # 7: Pause Characteristics
    "pause_count",
    "pause_ratio",
    "mean_pause_duration",
    "max_pause_duration",
    "total_pause_duration",
    
    # 8: Overall Typing Rhythm Metrics
    "typing_speed_cps",
    "typing_speed_wpm",
    "total_duration",
    "dwell_to_flight_ratio",
    "dwell_to_latency_ratio",
    "rollover_ratio",
    "fluidity_index",
]

# Task definitions for architectural compatibility tracking
TASK_CMU_BENCHMARK = "cmu_fixed_password_dot_tie5Roanl"
TASK_ZEROAUTH_LIVE = "zeroauth_live_phrase_i_love_machine_learning"


def compute_sample_std(values: List[float], mean_val: Optional[float] = None) -> float:
    """Computes unbiased sample standard deviation with Bessel correction (N - 1)."""
    n = len(values)
    if n <= 1:
        return 0.0
    if mean_val is None:
        mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return math.sqrt(max(0.0, variance))


def compute_rmssd(values: List[float]) -> float:
    """Computes Root Mean Square of Successive Differences (RMSSD) between adjacent values."""
    n = len(values)
    if n <= 1:
        return 0.0
    diff_sq_sum = sum((values[i + 1] - values[i]) ** 2 for i in range(n - 1))
    return math.sqrt(diff_sq_sum / (n - 1))


class BehaviouralFeatureExtractor:
    """
    Extracts consistent behavioural keystroke features across both benchmark datasets
    and live typing sessions.
    """

    def __init__(self, pause_threshold_seconds: float = DEFAULT_PAUSE_THRESHOLD_SECONDS):
        """
        Initializes the feature extractor.

        Args:
            pause_threshold_seconds: Latency threshold (in seconds) defining a typing pause/hesitation.
        """
        self.pause_threshold = pause_threshold_seconds

    def extract_from_timings(
        self,
        dwell_times: List[float],
        flight_times: List[float],
        key_pair_timings: Optional[List[float]] = None,
        total_duration: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Extracts the 8 core behavioural feature categories from raw timing lists.

        Args:
            dwell_times: List of positive hold times (KeyDown -> KeyUp) in seconds.
            flight_times: List of flight times (KeyUp -> KeyDown) in seconds (negative denotes rollover).
            key_pair_timings: Optional list of down-to-down latencies (KeyDown -> KeyDown) in seconds.
                              If omitted, computed as H_i + UD_i where possible.
            total_duration: Optional total elapsed duration in seconds.
                            If omitted, computed from key pairs + last dwell time.

        Returns:
            Dictionary containing all extracted behavioural features.
        """
        num_dwells = len(dwell_times)
        num_flights = len(flight_times)

        # Reconstruct key-pair timings if not directly provided
        if key_pair_timings is None or len(key_pair_timings) == 0:
            if num_dwells > 0 and num_flights > 0:
                min_len = min(num_dwells - 1, num_flights)
                key_pair_timings = [dwell_times[i] + flight_times[i] for i in range(min_len)]
            else:
                key_pair_timings = []

        num_pairs = len(key_pair_timings)

        # 1 & 2: Dwell time metrics
        if num_dwells > 0:
            mean_dwell = sum(dwell_times) / num_dwells
            std_dwell = compute_sample_std(dwell_times, mean_dwell)
        else:
            mean_dwell = 0.0
            std_dwell = 0.0

        # 3 & 4: Flight time metrics
        if num_flights > 0:
            mean_flight = sum(flight_times) / num_flights
            std_flight = compute_sample_std(flight_times, mean_flight)
        else:
            mean_flight = 0.0
            std_flight = 0.0

        # 5: Key-pair timing metrics (Down-to-Down)
        if num_pairs > 0:
            mean_kp = sum(key_pair_timings) / num_pairs
            std_kp = compute_sample_std(key_pair_timings, mean_kp)
        else:
            mean_kp = 0.0
            std_kp = 0.0

        # 6: Timing variability metrics
        cv_dwell = (std_dwell / mean_dwell) if mean_dwell > 1e-6 else 0.0
        cv_flight = (std_flight / abs(mean_flight)) if abs(mean_flight) > 1e-6 else 0.0
        cv_kp = (std_kp / mean_kp) if mean_kp > 1e-6 else 0.0
        rmssd_dwell = compute_rmssd(dwell_times)
        rmssd_flight = compute_rmssd(flight_times)

        # 7: Pause characteristics
        # Pauses are evaluated on inter-keystroke intervals (key-pair DD latency or flight time)
        pause_target_list = key_pair_timings if num_pairs > 0 else flight_times
        pauses = [t for t in pause_target_list if t >= self.pause_threshold]
        pause_count = len(pauses)
        pause_ratio = (pause_count / len(pause_target_list)) if pause_target_list else 0.0
        mean_pause_dur = (sum(pauses) / pause_count) if pause_count > 0 else 0.0
        max_pause_dur = max(pause_target_list) if pause_target_list else 0.0
        total_pause_dur = sum(pauses)

        # 8: Overall typing rhythm metrics
        # Compute total duration if not provided
        if total_duration is None or total_duration <= 0.0:
            if num_pairs > 0 and num_dwells > 0:
                total_duration = sum(key_pair_timings) + dwell_times[-1]
            elif num_dwells > 0:
                total_duration = sum(dwell_times) + sum(max(0.0, f) for f in flight_times)
            else:
                total_duration = 0.0

        total_keys = max(num_dwells, num_pairs + 1 if num_pairs > 0 else 0)
        typing_speed_cps = (total_keys / total_duration) if total_duration > 1e-6 else 0.0
        # Standard WPM definition: 1 word = 5 keystrokes
        typing_speed_wpm = typing_speed_cps * (60.0 / 5.0)

        dwell_to_flight_ratio = (mean_dwell / max(abs(mean_flight), 1e-6))
        dwell_to_latency_ratio = (mean_dwell / max(mean_kp, 1e-6))

        rollover_count = sum(1 for f in flight_times if f < 0.0)
        rollover_ratio = (rollover_count / num_flights) if num_flights > 0 else 0.0

        # Fluidity index: 1.0 minus key-pair coefficient of variation (bounded [0, 1])
        fluidity_index = max(0.0, min(1.0, 1.0 - cv_kp))

        return {
            "mean_dwell_time": round(mean_dwell, 6),
            "std_dwell_time": round(std_dwell, 6),
            "mean_flight_time": round(mean_flight, 6),
            "std_flight_time": round(std_flight, 6),
            "mean_key_pair_timing": round(mean_kp, 6),
            "std_key_pair_timing": round(std_kp, 6),
            "cv_dwell_time": round(cv_dwell, 6),
            "cv_flight_time": round(cv_flight, 6),
            "cv_key_pair_timing": round(cv_kp, 6),
            "rmssd_dwell_time": round(rmssd_dwell, 6),
            "rmssd_flight_time": round(rmssd_flight, 6),
            "pause_count": float(pause_count),
            "pause_ratio": round(pause_ratio, 6),
            "mean_pause_duration": round(mean_pause_dur, 6),
            "max_pause_duration": round(max_pause_dur, 6),
            "total_pause_duration": round(total_pause_dur, 6),
            "typing_speed_cps": round(typing_speed_cps, 6),
            "typing_speed_wpm": round(typing_speed_wpm, 6),
            "total_duration": round(total_duration, 6),
            "dwell_to_flight_ratio": round(dwell_to_flight_ratio, 6),
            "dwell_to_latency_ratio": round(dwell_to_latency_ratio, 6),
            "rollover_ratio": round(rollover_ratio, 6),
            "fluidity_index": round(fluidity_index, 6),
        }

    def extract_from_cmu_row(self, row: Dict[str, Any]) -> Dict[str, float]:
        """
        Extracts behavioural features from a CMU benchmark dataset dictionary row.
        Dynamically discovers dwell (H.*), flight (UD.*), and key-pair (DD.*) columns
        without assuming hardcoded column indices.

        Args:
            row: Dictionary of key-value pairs representing one CMU sample.

        Returns:
            Dictionary containing both the 8 behavioural features and sample metadata.
        """
        # Discover timing fields dynamically by prefix
        h_cols = sorted([k for k in row.keys() if k.startswith("H.")])
        ud_cols = sorted([k for k in row.keys() if k.startswith("UD.")])
        dd_cols = sorted([k for k in row.keys() if k.startswith("DD.")])

        dwell_times: List[float] = []
        for col in h_cols:
            val = row.get(col)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                dwell_times.append(float(val))

        flight_times: List[float] = []
        for col in ud_cols:
            val = row.get(col)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                flight_times.append(float(val))

        key_pair_timings: List[float] = []
        for col in dd_cols:
            val = row.get(col)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                key_pair_timings.append(float(val))

        features = self.extract_from_timings(
            dwell_times=dwell_times,
            flight_times=flight_times,
            key_pair_timings=key_pair_timings
        )

        return features

    def extract_from_raw_events(
        self,
        events: List[Dict[str, Any]],
        expected_text: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extracts behavioural features from live raw keystroke events.
        Accepts either:
        1. Discrete event stream:
           [{"key": "I", "event_type": "keydown", "timestamp": 1700000000.100}, ...]
        2. Paired keypress records:
           [{"key": "I", "press_time": 100.0, "release_time": 100.080}, ...]

        Args:
            events: Raw event list collected from browser or local input listener.
            expected_text: Optional target text (e.g., "I love machine learning").
                           If provided, validates input completeness.

        Returns:
            Dictionary containing:
            - 'features': Core 8 behavioural features dict.
            - 'raw_dwells': List of calculated dwell times.
            - 'raw_flights': List of calculated flight times.
            - 'raw_key_pairs': List of calculated key-pair timings.
            - 'typed_text': Reconstructed typed characters.
            - 'is_complete': Whether the sequence matched expected text length.
        """
        if not events:
            raise ValueError("Keystroke events list is empty.")

        # Determine input format
        first_event = events[0]
        if "press_time" in first_event and "release_time" in first_event:
            # Format 2: Paired records
            keypresses = events
        elif "event_type" in first_event or "type" in first_event:
            # Format 1: Discrete event stream, reconstruct paired presses
            keypresses = self._pair_discrete_events(events)
        else:
            raise ValueError("Unrecognized event format. Expected 'press_time'/'release_time' or 'event_type'.")

        if len(keypresses) < 2:
            raise ValueError(f"Insufficient keystrokes for feature extraction ({len(keypresses)} keys). Minimum is 2.")

        # Extract timings
        dwell_times: List[float] = []
        flight_times: List[float] = []
        key_pair_timings: List[float] = []
        typed_chars: List[str] = []

        for i, press in enumerate(keypresses):
            t_down = float(press["press_time"])
            t_up = float(press["release_time"])
            dwell = t_up - t_down
            dwell_times.append(dwell)
            typed_chars.append(str(press.get("key", "")))

            if i < len(keypresses) - 1:
                next_press = keypresses[i + 1]
                next_down = float(next_press["press_time"])
                flight = next_down - t_up
                flight_times.append(flight)
                key_pair = next_down - t_down
                key_pair_timings.append(key_pair)

        t_start = float(keypresses[0]["press_time"])
        t_end = float(keypresses[-1]["release_time"])
        total_duration = max(0.0, t_end - t_start)

        features = self.extract_from_timings(
            dwell_times=dwell_times,
            flight_times=flight_times,
            key_pair_timings=key_pair_timings,
            total_duration=total_duration
        )

        reconstructed_text = "".join(typed_chars)
        is_complete = True
        if expected_text is not None:
            # Check length and character match
            is_complete = (reconstructed_text == expected_text)

        return {
            "features": features,
            "raw_dwells": dwell_times,
            "raw_flights": flight_times,
            "raw_key_pairs": key_pair_timings,
            "typed_text": reconstructed_text,
            "is_complete": is_complete,
            "total_keys": len(keypresses)
        }

    def _pair_discrete_events(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Pairs sequential keydown and keyup events into duration records."""
        # Sort events by timestamp defensively
        sorted_events = sorted(events, key=lambda e: float(e.get("timestamp", 0.0)))
        
        pending_downs: Dict[str, List[float]] = {}
        paired_presses: List[Dict[str, Any]] = []

        for ev in sorted_events:
            ev_type = str(ev.get("event_type") or ev.get("type", "")).lower()
            key = str(ev.get("key", ""))
            ts = float(ev.get("timestamp", 0.0))

            if ev_type in ("keydown", "press", "down"):
                if key not in pending_downs:
                    pending_downs[key] = []
                pending_downs[key].append(ts)
            elif ev_type in ("keyup", "release", "up"):
                if key in pending_downs and len(pending_downs[key]) > 0:
                    down_ts = pending_downs[key].pop(0)
                    paired_presses.append({
                        "key": key,
                        "press_time": down_ts,
                        "release_time": ts
                    })

        # Sort paired presses by press_time
        paired_presses.sort(key=lambda x: x["press_time"])
        return paired_presses


def validate_task_compatibility(training_task: str, inference_task: str) -> Tuple[bool, str]:
    """
    Validates cross-task compatibility between training and inference tasks.
    Enforces the architectural constraint:
    CMU dataset evaluates a fixed 10-char password ('.tie5Roanl').
    Live ZeroAuth evaluates 'I love machine learning'.

    Returns:
        Tuple of (is_compatible: bool, rationale: str).
    """
    if training_task == inference_task:
        return True, f"Tasks are identical ({training_task}). Direct key-specific feature matching is valid."

    is_cmu_to_live = (
        training_task == TASK_CMU_BENCHMARK and inference_task == TASK_ZEROAUTH_LIVE
    ) or (
        "tie5Roanl" in training_task and "machine_learning" in inference_task
    )

    if is_cmu_to_live:
        rationale = (
            "TASK INCOMPATIBILITY ALERT:\n"
            "The CMU benchmark is derived from a fixed 10-character password task ('.tie5Roanl\\n').\n"
            "The live ZeroAuth application utilizes the natural-language phrase 'I love machine learning'.\n"
            "Digraph timings (e.g., DD.period.t, DD.five.Shift.r) DO NOT EXIST in the live phrase.\n"
            "Therefore, key-specific CMU models CANNOT directly authenticate natural-language typing.\n"
            "Mitigation: Use text-independent macro-behavioural features (typing speed, variability, rhythm,\n"
            "mean dwell, dwell-to-flight ratio) or train separate dedicated phrase models."
        )
        return False, rationale

    return False, f"Tasks '{training_task}' and '{inference_task}' differ in key sequence. Task validation required."
