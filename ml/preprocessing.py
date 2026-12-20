"""
ZeroAuth Machine Learning Module: Dataset Preprocessing
======================================================
Robust data cleaning, validation, outlier handling, session-based splitting,
and feature scaling for both the CMU Keystroke Benchmark and live keystroke streams.

Architectural Invariant Reminders:
- Operates strictly on the local client device.
- Never transmits raw keystroke data or feature vectors to the backend server.
- Splits benchmark samples strictly by session (Sessions 1-4 train, Sessions 5-8 test).
- Never randomly shuffles repeated samples across sessions.
- Preserves legitimate behavioural variations (such as key rollover, UD < 0).
- Adapts dynamically to input schemas without hardcoded assumptions.
- Supports both standard Python library and NumPy/Pandas if installed.
"""

import os
import sys
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

# Ensure base project directory is in sys.path when script is executed directly
_CURRENT_DIR = Path(__file__).resolve().parent
_BASE_DIR = _CURRENT_DIR.parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

try:
    from ml.feature_extraction import (
        BehaviouralFeatureExtractor,
        CORE_BEHAVIOURAL_FEATURES,
        DEFAULT_PAUSE_THRESHOLD_SECONDS,
        TASK_CMU_BENCHMARK,
        TASK_ZEROAUTH_LIVE,
        validate_task_compatibility
    )
except ImportError:
    from feature_extraction import (
        BehaviouralFeatureExtractor,
        CORE_BEHAVIOURAL_FEATURES,
        DEFAULT_PAUSE_THRESHOLD_SECONDS,
        TASK_CMU_BENCHMARK,
        TASK_ZEROAUTH_LIVE,
        validate_task_compatibility
    )


# Physiological timing bounds for human keyboard interaction
MIN_FEASIBLE_DWELL_SECONDS = 0.001   # 1 ms: mechanical switch minimum debounce
MAX_FEASIBLE_DWELL_SECONDS = 5.0     # 5 seconds: beyond this is a key stuck or hardware error
MAX_FEASIBLE_LATENCY_SECONDS = 30.0  # 30 seconds: beyond this is an interrupted trial


class PreprocessingReport:
    """Stores and summarizes preprocessing metrics and statistics."""

    def __init__(self):
        self.raw_sample_count: int = 0
        self.cleaned_sample_count: int = 0
        self.missing_values_count: int = 0
        self.invalid_timing_count: int = 0
        self.incomplete_samples_count: int = 0
        self.duplicate_samples_count: int = 0
        self.outliers_detected_count: int = 0
        self.rollover_instances_preserved: int = 0
        self.train_samples_count: int = 0
        self.test_samples_count: int = 0
        self.num_features_extracted: int = 0
        self.feature_names: List[str] = []
        self.per_column_missing: Dict[str, int] = {}
        self.outlier_justification: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_sample_count": self.raw_sample_count,
            "cleaned_sample_count": self.cleaned_sample_count,
            "samples_removed_total": self.raw_sample_count - self.cleaned_sample_count,
            "missing_values_count": self.missing_values_count,
            "per_column_missing": self.per_column_missing,
            "invalid_timing_count": self.invalid_timing_count,
            "incomplete_samples_count": self.incomplete_samples_count,
            "duplicate_samples_count": self.duplicate_samples_count,
            "outliers_detected_count": self.outliers_detected_count,
            "rollover_instances_preserved": self.rollover_instances_preserved,
            "train_samples_count": self.train_samples_count,
            "test_samples_count": self.test_samples_count,
            "train_test_split_ratio": (
                round(self.train_samples_count / max(1, self.cleaned_sample_count), 4)
            ),
            "num_features_extracted": self.num_features_extracted,
            "feature_names": self.feature_names,
            "outlier_handling_strategy": self.outlier_justification
        }


class KeystrokePreprocessor:
    """
    Cleans, validates, transforms, and splits keystroke dynamics datasets.
    Handles missing values, invalid values, duplicates, outliers, and session splits.
    """

    def __init__(
        self,
        min_dwell: float = MIN_FEASIBLE_DWELL_SECONDS,
        max_dwell: float = MAX_FEASIBLE_DWELL_SECONDS,
        max_latency: float = MAX_FEASIBLE_LATENCY_SECONDS,
        clip_extreme_outliers: bool = True,
        pause_threshold: float = DEFAULT_PAUSE_THRESHOLD_SECONDS
    ):
        self.min_dwell = min_dwell
        self.max_dwell = max_dwell
        self.max_latency = max_latency
        self.clip_extreme_outliers = clip_extreme_outliers
        self.extractor = BehaviouralFeatureExtractor(pause_threshold_seconds=pause_threshold)
        self.report = PreprocessingReport()

    def discover_columns(self, fieldnames: List[str]) -> Dict[str, List[str]]:
        """
        Dynamically analyzes column names without making rigid naming assumptions.
        Categorizes columns into metadata, hold/dwell, digraph flight, and digraph latency.
        """
        meta_candidates = ["subject", "participant", "user", "userid", "sessionindex", "session", "rep", "repetition"]
        
        metadata_cols = []
        dwell_cols = []
        flight_cols = []
        key_pair_cols = []
        other_cols = []

        for col in fieldnames:
            c_lower = col.lower()
            if any(c_lower == m for m in meta_candidates):
                metadata_cols.append(col)
            elif col.startswith("H.") or "dwell" in c_lower or "hold" in c_lower:
                dwell_cols.append(col)
            elif col.startswith("UD.") or "flight" in c_lower or "up_down" in c_lower:
                flight_cols.append(col)
            elif col.startswith("DD.") or "key_pair" in c_lower or "down_down" in c_lower or "latency" in c_lower:
                key_pair_cols.append(col)
            else:
                other_cols.append(col)

        return {
            "metadata": metadata_cols,
            "dwell": dwell_cols,
            "flight": flight_cols,
            "key_pair": key_pair_cols,
            "other": other_cols
        }

    def validate_and_clean_sample(
        self,
        row: Dict[str, Any],
        dwell_cols: List[str],
        flight_cols: List[str],
        key_pair_cols: List[str]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Validates an individual sample against physiological and biometric constraints.

        Returns:
            Tuple of (cleaned_row: Optional[Dict], rejection_reason: Optional[str]).
        """
        cleaned: Dict[str, Any] = {}

        # 1. Check metadata
        for k in ["subject", "sessionIndex", "rep"]:
            if k in row:
                cleaned[k] = row[k]

        # 2. Check missing values in timing columns
        all_timings = dwell_cols + flight_cols + key_pair_cols
        for col in all_timings:
            val = row.get(col)
            if val is None or val == "":
                self.report.missing_values_count += 1
                self.report.per_column_missing[col] = self.report.per_column_missing.get(col, 0) + 1
                return None, f"Missing value in timing column '{col}'"
            try:
                fval = float(val)
                if math.isnan(fval) or math.isinf(fval):
                    self.report.missing_values_count += 1
                    return None, f"NaN/Inf value in timing column '{col}'"
                cleaned[col] = fval
            except (ValueError, TypeError):
                self.report.invalid_timing_count += 1
                return None, f"Non-numeric value '{val}' in column '{col}'"

        # 3. Check incomplete samples (all required timing fields must be populated)
        if len(dwell_cols) > 0 and any(cleaned[c] is None for c in dwell_cols):
            self.report.incomplete_samples_count += 1
            return None, "Incomplete dwell timings"

        # 4. Check invalid timing values (Physiological Constraints)
        # 4a. Dwell times must be strictly positive (KeyDown -> KeyUp takes positive duration)
        for col in dwell_cols:
            dwell_val = cleaned[col]
            if dwell_val < self.min_dwell:
                self.report.invalid_timing_count += 1
                return None, f"Invalid dwell time {dwell_val:.4f}s < minimum {self.min_dwell}s in '{col}'"
            if dwell_val > self.max_dwell:
                self.report.invalid_timing_count += 1
                return None, f"Unphysiologically large dwell time {dwell_val:.4f}s > {self.max_dwell}s in '{col}'"

        # 4b. Key-pair latencies (Down-to-Down) must be strictly positive in sequential typing
        for col in key_pair_cols:
            dd_val = cleaned[col]
            if dd_val <= 0.0:
                self.report.invalid_timing_count += 1
                return None, f"Invalid down-to-down latency {dd_val:.4f}s <= 0 in '{col}'"

        # 4c. Flight times (UD): Negative flight times are VALID touch typing rollover.
        # Track rollover instances for behavioural verification.
        for col in flight_cols:
            ud_val = cleaned[col]
            if ud_val < 0.0:
                self.report.rollover_instances_preserved += 1

        # 5. Outlier handling
        # Extreme pauses (e.g., interrupted session where user stepped away > max_latency)
        for col in key_pair_cols + flight_cols:
            val = cleaned[col]
            if val > self.max_latency:
                self.report.outliers_detected_count += 1
                if self.clip_extreme_outliers:
                    # Winsorize / clip extreme trial pause to max_latency to retain legitimate sample
                    # without allowing mathematical divergence in gradient/covariance estimators
                    cleaned[col] = self.max_latency
                else:
                    return None, f"Outlier latency {val:.2f}s exceeds threshold {self.max_latency}s"

        return cleaned, None

    def clean_dataset(
        self,
        records: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Cleans a full dataset: handles missing values, invalid timings, incomplete samples,
        duplicate samples, and outliers.

        Args:
            records: List of raw dataset dictionaries.

        Returns:
            List of validated, cleaned sample dictionaries.
        """
        if not records:
            return []

        self.report.raw_sample_count = len(records)
        sample_keys = list(records[0].keys())
        col_map = self.discover_columns(sample_keys)

        dwell_cols = col_map["dwell"]
        flight_cols = col_map["flight"]
        key_pair_cols = col_map["key_pair"]
        all_timing_cols = dwell_cols + flight_cols + key_pair_cols

        cleaned_records: List[Dict[str, Any]] = []
        seen_timing_fingerprints = set()

        for idx, row in enumerate(records):
            cleaned_row, rejection_reason = self.validate_and_clean_sample(
                row, dwell_cols, flight_cols, key_pair_cols
            )

            if cleaned_row is None:
                continue

            # Duplicate detection: exact timing vector match across all timing features
            # (Microsecond-level identical timings indicate sensor replay or logging duplication)
            timing_signature = tuple(round(cleaned_row[col], 6) for col in all_timing_cols)
            if timing_signature in seen_timing_fingerprints:
                self.report.duplicate_samples_count += 1
                continue
            seen_timing_fingerprints.add(timing_signature)

            cleaned_records.append(cleaned_row)

        self.report.cleaned_sample_count = len(cleaned_records)
        self.report.outlier_justification = (
            f"Preserved touch-typing key rollover (UD < 0). "
            f"Preserved natural hesitations up to {self.max_latency}s. "
            f"Extreme pause intervals > {self.max_latency}s clipped to boundary."
        )

        return cleaned_records

    def extract_features_from_cleaned(
        self,
        cleaned_records: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Extracts consistent 8-category behavioural feature vectors for each cleaned record.
        """
        feature_records: List[Dict[str, Any]] = []

        for row in cleaned_records:
            feat_dict = self.extractor.extract_from_cmu_row(row)

            # Preserve metadata fields
            combined: Dict[str, Any] = {}
            for meta_col in ["subject", "sessionIndex", "rep"]:
                if meta_col in row:
                    combined[meta_col] = row[meta_col]

            # Assign train/test split indicator based on sessionIndex:
            # Sessions 1-4: train (1), Sessions 5-8: test (0)
            if "sessionIndex" in row:
                sess = int(row["sessionIndex"])
                combined["is_train"] = 1 if sess <= 4 else 0
            else:
                combined["is_train"] = 1

            # Append all extracted behavioural features
            combined.update(feat_dict)
            feature_records.append(combined)

        if feature_records:
            self.report.num_features_extracted = len(CORE_BEHAVIOURAL_FEATURES)
            self.report.feature_names = CORE_BEHAVIOURAL_FEATURES
            self.report.train_samples_count = sum(1 for r in feature_records if r.get("is_train") == 1)
            self.report.test_samples_count = sum(1 for r in feature_records if r.get("is_train") == 0)

        return feature_records

    def split_by_session(
        self,
        records: List[Dict[str, Any]],
        train_sessions: Tuple[int, ...] = (1, 2, 3, 4),
        test_sessions: Tuple[int, ...] = (5, 6, 7, 8)
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Splits benchmark samples strictly by session identifier.
        Sessions 1–4 are designated for training; Sessions 5–8 for testing.
        Guarantees that repeated samples from the same session are NEVER split across train/test sets.

        Args:
            records: List of sample or feature dictionaries containing 'sessionIndex'.
            train_sessions: Tuple of session indices for the training set.
            test_sessions: Tuple of session indices for the testing set.

        Returns:
            Tuple of (train_records, test_records).
        """
        train_set: List[Dict[str, Any]] = []
        test_set: List[Dict[str, Any]] = []

        for r in records:
            sess = int(r.get("sessionIndex", 1))
            if sess in train_sessions:
                train_set.append(r)
            elif sess in test_sessions:
                test_set.append(r)
            else:
                # Fallback rule: lower half sessions to train, upper to test
                if sess <= 4:
                    train_set.append(r)
                else:
                    test_set.append(r)

        return train_set, test_set


class KeystrokeFeatureScaler:
    """
    Standardization scaler fitted exclusively on training sessions (Sessions 1-4)
    and applied to testing sessions (Sessions 5-8) and live inference.
    Prevents data leakage.
    Supports pure Python list dictionaries and NumPy arrays.
    """

    def __init__(self, feature_keys: Optional[List[str]] = None):
        self.feature_keys = feature_keys or CORE_BEHAVIOURAL_FEATURES
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}
        self.is_fitted: bool = False

    def fit(self, train_records: List[Dict[str, Any]]) -> "KeystrokeFeatureScaler":
        """Calculates mean and standard deviation from training records only."""
        if not train_records:
            raise ValueError("Cannot fit scaler on empty training set.")

        n = len(train_records)
        for key in self.feature_keys:
            vals = [float(r[key]) for r in train_records if key in r]
            if not vals:
                self.means[key] = 0.0
                self.stds[key] = 1.0
                continue
            mean_v = sum(vals) / len(vals)
            var_v = sum((x - mean_v) ** 2 for x in vals) / max(1, len(vals) - 1)
            std_v = math.sqrt(max(0.0, var_v))
            # Epsilon safeguard against zero-variance features
            self.means[key] = mean_v
            self.stds[key] = std_v if std_v > 1e-6 else 1.0

        self.is_fitted = True
        return self

    def transform(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Scales records using fitted training parameters: z = (x - mu) / sigma."""
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before calling transform().")

        scaled_records: List[Dict[str, Any]] = []
        for r in records:
            scaled_r = dict(r)
            for key in self.feature_keys:
                if key in r:
                    x = float(r[key])
                    z = (x - self.means[key]) / self.stds[key]
                    scaled_r[key] = round(z, 6)
            scaled_records.append(scaled_r)

        return scaled_records

    def transform_single(self, feature_dict: Dict[str, float]) -> Dict[str, float]:
        """Transforms a single feature dictionary (for live local agent inference)."""
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before transforming live features.")

        scaled: Dict[str, float] = {}
        for key in self.feature_keys:
            if key in feature_dict:
                x = float(feature_dict[key])
                scaled[key] = (x - self.means[key]) / self.stds[key]
        return scaled

    def to_dict(self) -> Dict[str, Any]:
        """Exports scaler parameters for serialization and local agent loading."""
        return {
            "feature_keys": self.feature_keys,
            "means": self.means,
            "stds": self.stds,
            "is_fitted": self.is_fitted
        }

    def save(self, filepath: Path) -> None:
        """Saves scaler state to JSON."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: Path) -> "KeystrokeFeatureScaler":
        """Loads scaler state from JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        scaler = cls(feature_keys=data["feature_keys"])
        scaler.means = data["means"]
        scaler.stds = data["stds"]
        scaler.is_fitted = data["is_fitted"]
        return scaler


def write_csv_records(records: List[Dict[str, Any]], output_path: Path) -> None:
    """Helper to write dictionaries to CSV file."""
    if not records:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    headers = list(records[0].keys())
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(records)


def run_full_preprocessing_pipeline(
    raw_dataset_path: Optional[Path] = None,
    processed_dir: Optional[Path] = None
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], PreprocessingReport]:
    """
    Executes the complete Stage 3 preprocessing and behavioural feature extraction pipeline:
    1. Loads the raw CMU Keystroke Benchmark dataset.
    2. Cleans and validates data (missing values, invalid timings, duplicates, outliers).
    3. Extracts the 8 behavioural feature categories.
    4. Splits samples strictly by session (Sessions 1-4 train, Sessions 5-8 test).
    5. Fits KeystrokeFeatureScaler on training sessions only.
    6. Saves all processed artifacts to dataset/processed/.
    7. Returns (train_features, test_features, report).
    """
    base_dir = Path(__file__).resolve().parent.parent
    if raw_dataset_path is None:
        raw_dataset_path = base_dir / "dataset" / "raw" / "DSL-StrongPasswordData.csv"
    if processed_dir is None:
        processed_dir = base_dir / "dataset" / "processed"

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Preprocessing] Reading raw dataset from {raw_dataset_path}...")
    from ml.dataset_loader import CMUKeystrokeDataset
    loader = CMUKeystrokeDataset(raw_dataset_path)
    raw_records = loader.load()
    print(f"[Preprocessing] Loaded {len(raw_records):,} raw records.")

    preprocessor = KeystrokePreprocessor()
    print("[Preprocessing] Validating and cleaning records...")
    cleaned_records = preprocessor.clean_dataset(raw_records)
    print(f"[Preprocessing] Retained {len(cleaned_records):,} validated records.")

    print("[Preprocessing] Extracting 8 behavioural feature categories...")
    feature_records = preprocessor.extract_features_from_cleaned(cleaned_records)
    print(f"[Preprocessing] Generated feature matrix for {len(feature_records):,} samples.")

    print("[Preprocessing] Splitting by session (Sessions 1-4 Train, Sessions 5-8 Test)...")
    train_features, test_features = preprocessor.split_by_session(feature_records)
    print(f"[Preprocessing] Training samples (Sessions 1-4): {len(train_features):,}")
    print(f"[Preprocessing] Testing samples  (Sessions 5-8): {len(test_features):,}")

    # Fit feature scaler exclusively on training sessions
    print("[Preprocessing] Fitting feature scaler on training sessions (0 data leakage)...")
    scaler = KeystrokeFeatureScaler(CORE_BEHAVIOURAL_FEATURES)
    scaler.fit(train_features)
    scaler.save(processed_dir / "keystroke_scaler.json")

    # Save artifacts to dataset/processed/
    print(f"[Preprocessing] Saving processed datasets to {processed_dir}...")
    write_csv_records(feature_records, processed_dir / "cmu_features_all.csv")
    write_csv_records(train_features, processed_dir / "cmu_train_features.csv")
    write_csv_records(test_features, processed_dir / "cmu_test_features.csv")

    # Save preprocessing summary report
    summary_path = processed_dir / "preprocessing_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(preprocessor.report.to_dict(), f, indent=2)

    # Save feature metadata description
    feature_meta = {
        "dataset_task": TASK_CMU_BENCHMARK,
        "live_target_task": TASK_ZEROAUTH_LIVE,
        "compatibility_status": "Different tasks. Models trained on key-specific timings cannot evaluate live phrase without adaptation.",
        "feature_count": len(CORE_BEHAVIOURAL_FEATURES),
        "features": {
            "mean_dwell_time": "Average duration keys are pressed down in seconds (sum(H) / N).",
            "std_dwell_time": "Standard deviation of key hold durations in seconds.",
            "mean_flight_time": "Average latency from key release to next key press (KeyUp -> KeyDown).",
            "std_flight_time": "Standard deviation of flight times in seconds.",
            "mean_key_pair_timing": "Average down-to-down digraph latency in seconds (KeyDown -> KeyDown).",
            "std_key_pair_timing": "Standard deviation of down-to-down digraph latencies.",
            "cv_dwell_time": "Coefficient of variation for dwell times (std_dwell / mean_dwell).",
            "cv_flight_time": "Coefficient of variation for flight times (std_flight / abs(mean_flight)).",
            "cv_key_pair_timing": "Coefficient of variation for key-pair timing (std_kp / mean_kp).",
            "rmssd_dwell_time": "Root mean square of successive differences for key hold durations.",
            "rmssd_flight_time": "Root mean square of successive differences for flight latencies.",
            "pause_count": f"Count of inter-key transitions exceeding pause threshold ({preprocessor.extractor.pause_threshold}s).",
            "pause_ratio": "Proportion of inter-key transitions classified as hesitations/pauses.",
            "mean_pause_duration": "Average duration of pauses exceeding hesitation threshold.",
            "max_pause_duration": "Longest single inter-key latency observed in the attempt.",
            "total_pause_duration": "Cumulative duration of all hesitation pauses in seconds.",
            "typing_speed_cps": "Characters/keystrokes per second (total keys / total elapsed duration).",
            "typing_speed_wpm": "Words per minute equivalent (typing_speed_cps * 60 / 5).",
            "total_duration": "Total elapsed typing duration from first keydown to last keyup.",
            "dwell_to_flight_ratio": "Ratio of mean dwell time to mean flight time (staccato vs legato).",
            "dwell_to_latency_ratio": "Ratio of mean dwell time to mean key-pair latency.",
            "rollover_ratio": "Proportion of transitions with negative flight time (key overlap / touch typing).",
            "fluidity_index": "Rhythm consistency metric: 1.0 - min(1.0, cv_key_pair_timing) [0, 1]."
        }
    }
    with open(processed_dir / "feature_descriptions.json", "w", encoding="utf-8") as f:
        json.dump(feature_meta, f, indent=2)

    print("[Preprocessing] Pipeline completed successfully.")
    return train_features, test_features, preprocessor.report


if __name__ == "__main__":
    train_set, test_set, rep = run_full_preprocessing_pipeline()
    print("=" * 60)
    print("ZEROAUTH STAGE 3 PREPROCESSING & FEATURE EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"Raw Input Samples   : {rep.raw_sample_count:,}")
    print(f"Cleaned Valid Rows  : {rep.cleaned_sample_count:,}")
    print(f"Missing Values      : {rep.missing_values_count}")
    print(f"Invalid Values      : {rep.invalid_timing_count}")
    print(f"Duplicates Removed  : {rep.duplicate_samples_count}")
    print(f"Extreme Outliers    : {rep.outliers_detected_count} (clipped to physiological bound)")
    print(f"Touch Rollovers     : {rep.rollover_instances_preserved:,} (preserved)")
    print(f"Training Samples    : {rep.train_samples_count:,} (Sessions 1-4)")
    print(f"Testing Samples     : {rep.test_samples_count:,} (Sessions 5-8)")
    print(f"Extracted Features  : {rep.num_features_extracted} behavioural metrics")
    print("=" * 60)
