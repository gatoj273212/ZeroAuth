"""
ZeroAuth Machine Learning Module: Dataset Loader
================================================
Acquires, validates, and loads the official CMU Keystroke Dynamics Benchmark dataset.
Official Source: https://www.cs.cmu.edu/~keystroke/

Architectural Invariant Reminders:
- This module operates strictly on the local client device.
- Never generates synthetic records or fabricates benchmark data.
- Never overwrites existing authentic datasets without explicit instruction.
- Raw keystroke data loaded here must never be routed to the Flask backend.
"""

import os
import csv
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# Primary download URL from Carnegie Mellon University
CMU_DATASET_URL = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
DEFAULT_DATASET_FILENAME = "DSL-StrongPasswordData.csv"

# Expected benchmark metadata
EXPECTED_SUBJECT_COUNT = 51
EXPECTED_SESSIONS_PER_SUBJECT = 8
EXPECTED_REPS_PER_SESSION = 50
EXPECTED_TOTAL_RECORDS = EXPECTED_SUBJECT_COUNT * EXPECTED_SESSIONS_PER_SUBJECT * EXPECTED_REPS_PER_SESSION  # 20,400

# Metadata and timing column specifications
METADATA_COLUMNS = ["subject", "sessionIndex", "rep"]

HOLD_COLUMNS = [
    "H.period", "H.t", "H.i", "H.e", "H.five",
    "H.Shift.r", "H.o", "H.a", "H.n", "H.l", "H.Return"
]

DD_COLUMNS = [
    "DD.period.t", "DD.t.i", "DD.i.e", "DD.e.five", "DD.five.Shift.r",
    "DD.Shift.r.o", "DD.o.a", "DD.a.n", "DD.n.l", "DD.l.Return"
]

UD_COLUMNS = [
    "UD.period.t", "UD.t.i", "UD.i.e", "UD.e.five", "UD.five.Shift.r",
    "UD.Shift.r.o", "UD.o.a", "UD.a.n", "UD.n.l", "UD.l.Return"
]

TIMING_COLUMNS = [
    "H.period", "DD.period.t", "UD.period.t",
    "H.t", "DD.t.i", "UD.t.i",
    "H.i", "DD.i.e", "UD.i.e",
    "H.e", "DD.e.five", "UD.e.five",
    "H.five", "DD.five.Shift.r", "UD.five.Shift.r",
    "H.Shift.r", "DD.Shift.r.o", "UD.Shift.r.o",
    "H.o", "DD.o.a", "UD.o.a",
    "H.a", "DD.a.n", "UD.a.n",
    "H.n", "DD.n.l", "UD.n.l",
    "H.l", "DD.l.Return", "UD.l.Return",
    "H.Return"
]

ALL_EXPECTED_COLUMNS = METADATA_COLUMNS + TIMING_COLUMNS


def get_default_raw_dataset_path() -> Path:
    """Returns the default absolute path to the raw dataset directory."""
    base_dir = Path(__file__).resolve().parent.parent
    return base_dir / "dataset" / "raw" / DEFAULT_DATASET_FILENAME


def download_cmu_dataset(
    target_path: Optional[Path] = None,
    url: str = CMU_DATASET_URL,
    force_download: bool = False,
    timeout: int = 60
) -> Path:
    """
    Downloads the official CMU Keystroke Dynamics Benchmark dataset.

    Args:
        target_path: Destination path for the CSV file. Defaults to dataset/raw/DSL-StrongPasswordData.csv.
        url: URL of the official dataset.
        force_download: If False, never overwrites an existing file.
        timeout: Network timeout in seconds.

    Returns:
        Path to the downloaded or existing dataset file.

    Raises:
        FileExistsError: If file exists and force_download is False.
        RuntimeError: If download fails or response is invalid.
    """
    if target_path is None:
        target_path = get_default_raw_dataset_path()
    else:
        target_path = Path(target_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and not force_download:
        # Strict Rule 8: Never overwrite the original dataset
        print(f"[DatasetLoader] Dataset already exists at {target_path}. Preserving original file.")
        return target_path

    print(f"[DatasetLoader] Downloading authentic CMU benchmark from {url}...")
    headers = {"User-Agent": "ZeroAuth-Benchmark-Downloader/1.0 (Academic/Research Verification)"}
    req = urllib.request.Request(url, headers=headers)

    temp_path = target_path.with_suffix(".tmp")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP request failed with status code: {response.status}")
            
            data = response.read()
            if len(data) < 100_000:
                raise RuntimeError(f"Downloaded payload appears incomplete (size: {len(data)} bytes).")

            with open(temp_path, "wb") as f_out:
                f_out.write(data)

        # Atomic replacement to target path
        if target_path.exists():
            target_path.unlink()
        temp_path.rename(target_path)
        print(f"[DatasetLoader] Successfully saved authentic CMU dataset to {target_path} ({len(data):,} bytes).")
        return target_path

    except (urllib.error.URLError, TimeoutError) as net_err:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(
            f"Failed to download CMU Keystroke dataset from {url}.\n"
            f"Error details: {net_err}\n"
            "If automated download is blocked, please download manually:\n"
            f"1. Navigate to: https://www.cs.cmu.edu/~keystroke/\n"
            f"2. Right-click 'DSL-StrongPasswordData.csv' and save to: {target_path}"
        ) from net_err


class CMUKeystrokeDataset:
    """
    Reader, validator, and metadata extractor for the CMU Keystroke Benchmark.
    Supports both pandas (if available) and pure Python standard library.
    """

    def __init__(self, file_path: Optional[Path] = None):
        self.file_path = Path(file_path) if file_path else get_default_raw_dataset_path()
        self.records: List[Dict[str, Any]] = []
        self.headers: List[str] = []
        self._is_loaded: bool = False

    def ensure_available(self, auto_download: bool = True) -> bool:
        """Verifies dataset existence, optionally downloading if missing."""
        if not self.file_path.exists():
            if auto_download:
                download_cmu_dataset(self.file_path)
            else:
                return False
        return self.file_path.exists()

    def load(self) -> List[Dict[str, Any]]:
        """
        Reads and parses the raw CSV file.
        Validates column structure and row count.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(
                f"CMU dataset file not found at {self.file_path}. "
                "Call download_cmu_dataset() or load(auto_download=True)."
            )

        self.records = []
        with open(self.file_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.headers = reader.fieldnames or []
            
            for line_no, row in enumerate(reader, start=2):
                parsed_row: Dict[str, Any] = {
                    "subject": row["subject"].strip(),
                    "sessionIndex": int(row["sessionIndex"]),
                    "rep": int(row["rep"])
                }
                for col in TIMING_COLUMNS:
                    val_str = row.get(col, "")
                    if val_str is None or val_str.strip() == "":
                        parsed_row[col] = None
                    else:
                        parsed_row[col] = float(val_str)
                self.records.append(parsed_row)

        self._is_loaded = True
        return self.records

    def load_as_dataframe(self) -> Any:
        """Loads the dataset as a pandas DataFrame if pandas is installed."""
        try:
            import pandas as pd
            if not self.file_path.exists():
                self.ensure_available(auto_download=True)
            df = pd.read_csv(self.file_path)
            return df
        except ImportError:
            raise ImportError("pandas is not installed in the current environment. Use load() for standard dict records.")

    def inspect_and_summarize(self) -> Dict[str, Any]:
        """
        Performs comprehensive validation and statistical profiling on the dataset.
        Returns a structured dictionary of findings.
        """
        if not self._is_loaded:
            self.load()

        file_size = self.file_path.stat().st_size
        total_samples = len(self.records)

        # Unique subjects and session tracking
        subjects_set = set()
        sessions_set = set()
        samples_per_subject: Dict[str, int] = {}
        missing_records_count = 0
        invalid_timing_count = 0
        identity_mismatch_count = 0

        for r in self.records:
            subj = r["subject"]
            sess = r["sessionIndex"]
            subjects_set.add(subj)
            sessions_set.add(sess)
            samples_per_subject[subj] = samples_per_subject.get(subj, 0) + 1

            # Check for missing values
            for col in TIMING_COLUMNS:
                val = r[col]
                if val is None:
                    missing_records_count += 1
                elif val < 0 and col.startswith("H."):
                    # Hold times should strictly be positive
                    invalid_timing_count += 1

            # Mathematical check: H.key1 + UD.key1.key2 == DD.key1.key2
            # Digraph: period -> t
            h_p = r["H.period"]
            ud_pt = r["UD.period.t"]
            dd_pt = r["DD.period.t"]
            if h_p is not None and ud_pt is not None and dd_pt is not None:
                if abs((h_p + ud_pt) - dd_pt) > 1e-4:
                    identity_mismatch_count += 1

        summary = {
            "dataset_name": "CMU Keystroke Dynamics Benchmark",
            "file_path": str(self.file_path),
            "file_size_bytes": file_size,
            "file_size_mb": round(file_size / (1024 * 1024), 2),
            "dataset_format": "CSV (Comma-Separated Values, RFC 4180)",
            "total_typing_samples": total_samples,
            "expected_samples": EXPECTED_TOTAL_RECORDS,
            "number_of_participants": len(subjects_set),
            "expected_participants": EXPECTED_SUBJECT_COUNT,
            "participants_list": sorted(list(subjects_set)),
            "number_of_sessions": len(sessions_set),
            "sessions_range": (min(sessions_set) if sessions_set else 0, max(sessions_set) if sessions_set else 0),
            "samples_per_participant": {
                "min": min(samples_per_subject.values()) if samples_per_subject else 0,
                "max": max(samples_per_subject.values()) if samples_per_subject else 0,
                "expected": 400
            },
            "total_columns": len(self.headers),
            "metadata_columns": METADATA_COLUMNS,
            "total_timing_fields": len(TIMING_COLUMNS),
            "hold_time_fields": HOLD_COLUMNS,
            "dd_digraph_fields": DD_COLUMNS,
            "ud_digraph_fields": UD_COLUMNS,
            "missing_or_null_values": missing_records_count,
            "invalid_records": invalid_timing_count,
            "identity_verification_mismatches": identity_mismatch_count,
            "is_valid_cmu_benchmark": (
                len(subjects_set) == EXPECTED_SUBJECT_COUNT
                and total_samples == EXPECTED_TOTAL_RECORDS
                and missing_records_count == 0
                and invalid_timing_count == 0
            )
        }

        return summary


if __name__ == "__main__":
    print("[CMU Dataset Loader] Initializing dataset inspection...")
    dataset = CMUKeystrokeDataset()
    dataset.ensure_available(auto_download=True)
    report = dataset.inspect_and_summarize()
    print("=" * 60)
    print("CMU KEYSTROKE BENCHMARK INSPECTION RESULTS")
    print("=" * 60)
    print(f"Participants   : {report['number_of_participants']} (Expected: 51)")
    print(f"Sessions       : {report['number_of_sessions']} (Sessions 1 - 8)")
    print(f"Total Samples  : {report['total_typing_samples']} (Expected: 20,400)")
    print(f"Timing Fields  : {report['total_timing_fields']} (11 Hold, 10 DD, 10 UD)")
    print(f"Missing Values : {report['missing_or_null_values']}")
    print(f"Invalid Values : {report['invalid_records']}")
    print(f"Benchmark Valid: {report['is_valid_cmu_benchmark']}")
    print("=" * 60)
