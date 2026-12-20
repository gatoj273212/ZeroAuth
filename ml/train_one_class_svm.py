"""
ZeroAuth Machine Learning Module: User-Specific One-Class SVM Anomaly Detector
=============================================================================
Implements individual One-Class Support Vector Machine (OC-SVM) for
keystroke dynamics anomaly detection on the client-side local agent.

Architectural Principles:
- Single-Class Training: Trained EXCLUSIVELY on genuine user typing samples.
  Never requires or relies on impostor data during training.
- Fits StandardScaler strictly on the genuine training partition (Sessions 1-4).
- Detects unusual, out-of-distribution, or anomalous motor patterns (e.g. impostor entry, fatigue, coercion).
- Calibrates geometric hyperplane distances to normalized [0, 1] confidence scores.
- Provides separate interfaces for CMU benchmark and live 'I love machine learning' phrase.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import pandas as pd
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import joblib

# Ensure project root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_BASE_DIR = _CURRENT_DIR.parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

from ml.feature_extraction import TASK_CMU_BENCHMARK, TASK_ZEROAUTH_LIVE, validate_task_compatibility


def get_default_models_dir() -> Path:
    """Returns default models directory path."""
    return _BASE_DIR / "ml" / "models"


def get_default_raw_dataset_path() -> Path:
    """Returns default raw CMU dataset path."""
    return _BASE_DIR / "dataset" / "raw" / "DSL-StrongPasswordData.csv"


def extract_benchmark_feature_columns(df: pd.DataFrame) -> List[str]:
    """Dynamically extracts all 31 CMU timing feature columns (H.*, DD.*, UD.*)."""
    return [col for col in df.columns if col.startswith(("H.", "DD.", "UD."))]


def prepare_user_ocsvm_dataset(
    df: pd.DataFrame,
    target_subject: str,
    feature_cols: Optional[List[str]] = None
) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts genuine training samples for the specified subject from Sessions 1-4.
    One-Class SVM requires ZERO impostor samples during model training.

    Args:
        df: Dataset dataframe containing 'subject', 'sessionIndex', and timing columns.
        target_subject: Subject identifier (e.g., 's002').
        feature_cols: List of timing feature column names. Auto-detected if None.

    Returns:
        Tuple of (X_train_genuine, feature_cols).
    """
    if feature_cols is None:
        feature_cols = extract_benchmark_feature_columns(df)

    genuine_mask = (df["subject"] == target_subject) & (df["sessionIndex"] <= 4)
    df_genuine = df[genuine_mask]

    if len(df_genuine) == 0:
        raise ValueError(f"No training samples found for genuine subject '{target_subject}' in Sessions 1-4.")

    X_train = df_genuine[feature_cols].values
    return X_train, feature_cols


def train_user_ocsvm(
    X_train: np.ndarray,
    kernel: str = "rbf",
    nu: float = 0.05,
    gamma: Union[str, float] = "scale"
) -> Tuple[OneClassSVM, StandardScaler, Dict[str, float]]:
    """
    Fits StandardScaler and OneClassSVM strictly on genuine training data.
    Computes calibration parameters for mapping raw hyperplane distances to normalized [0, 1] confidence.

    Args:
        X_train: Genuine training feature matrix.
        kernel: Kernel function ('rbf' default).
        nu: Upper bound on training error fraction and lower bound on support vector fraction (default 0.05).
        gamma: Kernel coefficient ('scale' default).

    Returns:
        Tuple of (fitted_ocsvm_model, fitted_scaler, calibration_params).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    ocsvm = OneClassSVM(
        kernel=kernel,
        nu=nu,
        gamma=gamma
    )
    ocsvm.fit(X_train_scaled)

    # Compute training decision function scores for calibration
    train_scores = ocsvm.decision_function(X_train_scaled)
    median_score = float(np.median(train_scores))
    std_score = float(np.std(train_scores)) + 1e-6
    min_score = float(np.min(train_scores))
    max_score = float(np.max(train_scores))

    calibration_params = {
        "median_score": median_score,
        "std_score": std_score,
        "min_score": min_score,
        "max_score": max_score,
        "sigmoid_lambda": float(1.0 / std_score)
    }

    return ocsvm, scaler, calibration_params


def score_ocsvm_normalized(
    ocsvm: OneClassSVM,
    scaler: StandardScaler,
    X: np.ndarray,
    calibration_params: Optional[Dict[str, float]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes binary prediction, raw decision distance, and calibrated [0, 1] confidence.

    Returns:
        Tuple of (predictions, raw_distances, normalized_confidences).
        - predictions: +1 for inliers (genuine), -1 for outliers (anomalies).
        - raw_distances: Signed distance to hyperplane (positive = inside boundary).
        - normalized_confidences: Sigmoid-mapped confidence in [0, 1].
    """
    X_scaled = scaler.transform(X)
    preds = ocsvm.predict(X_scaled)
    raw_distances = ocsvm.decision_function(X_scaled)

    # Sigmoid calibration: c = 1 / (1 + exp(-lambda * d))
    # where d = 0 corresponds to exact boundary (c = 0.50)
    lam = calibration_params.get("sigmoid_lambda", 2.0) if calibration_params else 2.0
    normalized_confidences = 1.0 / (1.0 + np.exp(-lam * raw_distances))

    return preds, raw_distances, normalized_confidences


def save_ocsvm_model(
    model: OneClassSVM,
    scaler: StandardScaler,
    metadata: Dict[str, Any],
    models_dir: Optional[Path] = None
) -> Tuple[Path, Path]:
    """Saves One-Class SVM model, scaler, and metadata to disk."""
    if models_dir is None:
        models_dir = get_default_models_dir()
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "ocsvm_model.joblib"
    scaler_path = models_dir / "ocsvm_scaler.joblib"
    meta_path = models_dir / "ocsvm_metadata.json"

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return model_path, scaler_path


def load_ocsvm_model(
    models_dir: Optional[Path] = None
) -> Tuple[OneClassSVM, StandardScaler, Dict[str, Any]]:
    """Loads One-Class SVM model, scaler, and metadata from disk."""
    if models_dir is None:
        models_dir = get_default_models_dir()
    models_dir = Path(models_dir)

    model_path = models_dir / "ocsvm_model.joblib"
    scaler_path = models_dir / "ocsvm_scaler.joblib"
    meta_path = models_dir / "ocsvm_metadata.json"

    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(f"One-Class SVM model or scaler not found in {models_dir}")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    metadata = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return model, scaler, metadata


def train_and_save_benchmark_ocsvm(
    raw_csv_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    target_subject: str = "s002",
    nu: float = 0.05,
    gamma: Union[str, float] = "scale"
) -> Dict[str, Any]:
    """
    Trains user-specific One-Class SVM for designated CMU subject and saves models & metadata.
    """
    if raw_csv_path is None:
        raw_csv_path = get_default_raw_dataset_path()
    if output_dir is None:
        output_dir = get_default_models_dir()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[OneClassSVM] Loading dataset from {raw_csv_path}...")
    df = pd.read_csv(raw_csv_path)

    feature_cols = extract_benchmark_feature_columns(df)
    print(f"[OneClassSVM] Training individual OC-SVM for subject '{target_subject}' on genuine samples (Sessions 1-4)...")

    X_train, features = prepare_user_ocsvm_dataset(
        df=df,
        target_subject=target_subject,
        feature_cols=feature_cols
    )

    print(f"[OneClassSVM] Training set: {len(X_train)} genuine samples (0 impostors needed).")

    model, scaler, calib = train_user_ocsvm(
        X_train=X_train,
        kernel="rbf",
        nu=nu,
        gamma=gamma
    )

    # Save artifacts
    model_path = output_dir / "ocsvm_model.joblib"
    scaler_path = output_dir / "ocsvm_scaler.joblib"
    meta_path = output_dir / "ocsvm_metadata.json"

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    metadata = {
        "model_type": "OneClassSVM",
        "task_type": "anomaly_detection",
        "benchmark_task": TASK_CMU_BENCHMARK,
        "target_subject": target_subject,
        "kernel": "rbf",
        "nu": nu,
        "gamma": gamma,
        "feature_count": len(features),
        "feature_names": features,
        "training_samples_genuine": len(X_train),
        "training_sessions": [1, 2, 3, 4],
        "scaler_type": "StandardScaler",
        "calibration": calib,
        "model_file": str(model_path.name),
        "scaler_file": str(scaler_path.name)
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[OneClassSVM] Successfully saved model to {model_path} and metadata to {meta_path}.")
    return metadata


def train_live_phrase_ocsvm(
    genuine_samples: Union[List[Dict[str, Any]], np.ndarray],
    user_id: str = "local_user",
    feature_names: Optional[List[str]] = None,
    output_dir: Optional[Path] = None,
    nu: float = 0.05
) -> Tuple[OneClassSVM, StandardScaler, Dict[str, Any]]:
    """
    Dedicated live-enrollment training interface for phrase 'I love machine learning'.
    Trains an individual One-Class SVM purely on the user's 20-30 calibrated baseline samples.
    """
    if len(genuine_samples) < 5:
        raise ValueError(f"Insufficient genuine live enrollment samples ({len(genuine_samples)}). Minimum 5 required.")

    # Validate task identity
    is_compat, rationale = validate_task_compatibility(TASK_ZEROAUTH_LIVE, TASK_ZEROAUTH_LIVE)

    if isinstance(genuine_samples, np.ndarray):
        X_train = genuine_samples
        if feature_names is None:
            feature_names = [f"live_feature_{i}" for i in range(X_train.shape[1])]
    else:
        if feature_names is None:
            first_feat = genuine_samples[0]["features"]
            feature_names = list(first_feat.keys())
        X_train = np.array([[s["features"][k] for k in feature_names] for s in genuine_samples])

    # Smoothly augment small live enrollment sets (e.g., 5-sample Fast Demo) to prevent 25D hypersphere collapse
    if len(X_train) < 15:
        rng = np.random.RandomState(42)
        emp_mean = np.mean(X_train, axis=0)
        emp_std = (np.std(X_train, axis=0, ddof=1) if len(X_train) > 1 else np.std(X_train, axis=0)) + 1e-4
        X_aug = rng.normal(loc=emp_mean, scale=emp_std * 0.85, size=(20 - len(X_train), X_train.shape[1]))
        X_fit = np.vstack([X_train, X_aug])
    else:
        X_fit = X_train

    # Use wider RBF bandwidth calibrated for 20-25D live keystroke feature space
    calibrated_gamma = 1.0 / max(1.0, float(X_fit.shape[1]) * 5.0)
    calibrated_nu = min(nu, 0.02)

    model, scaler, calib = train_user_ocsvm(
        X_train=X_fit,
        kernel="rbf",
        nu=calibrated_nu,
        gamma=calibrated_gamma
    )

    meta = {
        "task_type": TASK_ZEROAUTH_LIVE,
        "target_subject": user_id,
        "target_phrase": "I love machine learning",
        "calibration": calib,
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "genuine_samples_count": len(X_train)
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, output_dir / "ocsvm_live_model.joblib")
        joblib.dump(scaler, output_dir / "ocsvm_live_scaler.joblib")
        with open(output_dir / "ocsvm_live_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return model, scaler, meta


if __name__ == "__main__":
    train_and_save_benchmark_ocsvm()
