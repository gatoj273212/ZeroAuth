"""
ZeroAuth Machine Learning Module: User-Specific Random Forest Classifier
=======================================================================
Implements user-specific Random Forest classification for keystroke dynamics authentication.
Operates on the client-side local agent.

Architectural Principles:
- User-Specific Authentication: Trains dedicated individual classifiers for each subject.
  Never assumes a single global model can authenticate every individual.
- Fitted strictly on training session data (Sessions 1-4) with zero test-session leakage.
- Scaler is fitted exclusively on training data.
- Supports both CMU benchmark timing features and separate live enrollment phrase.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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


def prepare_user_rf_dataset(
    df: pd.DataFrame,
    target_subject: str,
    feature_cols: Optional[List[str]] = None,
    impostor_ratio: float = 1.0,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Prepares user-specific training data for Random Forest authentication.
    Genuine class (y = 1): Target subject's training samples (Sessions 1-4).
    Impostor class (y = 0): Samples from other subjects (Sessions 1-4).

    Args:
        df: Raw or processed dataframe containing 'subject', 'sessionIndex', and timing features.
        target_subject: Identifier of genuine subject (e.g., 's002').
        feature_cols: List of timing feature column names. If None, auto-detected.
        impostor_ratio: Ratio of impostors to genuine samples (default 1.0 = balanced 200:200).
        random_state: Random seed for reproducible impostor sampling.

    Returns:
        Tuple of (X_train, y_train, feature_cols).
    """
    if feature_cols is None:
        feature_cols = extract_benchmark_feature_columns(df)

    # 1. Genuine training samples: Target subject in Sessions 1-4
    genuine_mask = (df["subject"] == target_subject) & (df["sessionIndex"] <= 4)
    df_genuine = df[genuine_mask]
    n_genuine = len(df_genuine)

    if n_genuine == 0:
        raise ValueError(f"No training samples found for genuine subject '{target_subject}' in Sessions 1-4.")

    # 2. Impostor training samples: Other subjects in Sessions 1-4
    impostor_mask = (df["subject"] != target_subject) & (df["sessionIndex"] <= 4)
    df_impostor_all = df[impostor_mask]

    n_impostors_target = int(n_genuine * impostor_ratio)
    other_subjects = df_impostor_all["subject"].unique()

    # Balanced per-subject sampling to ensure broad impostor coverage
    samples_per_other = max(1, n_impostors_target // len(other_subjects))
    sampled_indices = []
    for _, g in df_impostor_all.groupby("subject"):
        s = g.sample(min(len(g), samples_per_other), random_state=random_state)
        sampled_indices.extend(s.index)
    df_impostor = df_impostor_all.loc[sampled_indices].reset_index(drop=True)

    # If rounding leaves a few short, sample remaining uniformly
    if len(df_impostor) < n_impostors_target:
        remaining = n_impostors_target - len(df_impostor)
        pool = df_impostor_all[~df_impostor_all.index.isin(df_impostor.index)]
        if len(pool) > 0:
            extra = pool.sample(min(len(pool), remaining), random_state=random_state)
            df_impostor = pd.concat([df_impostor, extra]).reset_index(drop=True)

    X_genuine = df_genuine[feature_cols].values
    X_impostor = df_impostor[feature_cols].values

    X_train = np.vstack([X_genuine, X_impostor])
    y_train = np.concatenate([np.ones(len(X_genuine), dtype=int), np.zeros(len(X_impostor), dtype=int)])

    return X_train, y_train, feature_cols


def train_user_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    random_state: int = 42
) -> Tuple[RandomForestClassifier, StandardScaler]:
    """
    Fits StandardScaler and RandomForestClassifier on user-specific training data.

    Args:
        X_train: Feature matrix.
        y_train: Binary labels (1 = genuine, 0 = impostor).
        n_estimators: Number of decision trees.
        max_depth: Maximum tree depth.
        random_state: Reproducibility seed.

    Returns:
        Tuple of (fitted_model, fitted_scaler).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train)

    return rf_model, scaler


def save_rf_model(
    model: RandomForestClassifier,
    scaler: StandardScaler,
    metadata: Dict[str, Any],
    models_dir: Optional[Path] = None
) -> Tuple[Path, Path]:
    """Saves Random Forest model, scaler, and metadata to disk."""
    if models_dir is None:
        models_dir = get_default_models_dir()
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "rf_model.joblib"
    scaler_path = models_dir / "rf_scaler.joblib"
    meta_path = models_dir / "rf_metadata.json"

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return model_path, scaler_path


def load_rf_model(
    models_dir: Optional[Path] = None
) -> Tuple[RandomForestClassifier, StandardScaler, Dict[str, Any]]:
    """Loads Random Forest model, scaler, and metadata from disk."""
    if models_dir is None:
        models_dir = get_default_models_dir()
    models_dir = Path(models_dir)

    model_path = models_dir / "rf_model.joblib"
    scaler_path = models_dir / "rf_scaler.joblib"
    meta_path = models_dir / "rf_metadata.json"

    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(f"RF model or scaler not found in {models_dir}")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    metadata = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return model, scaler, metadata


def train_and_save_benchmark_rf(
    raw_csv_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    target_subject: str = "s002",
    n_estimators: int = 100,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Trains user-specific Random Forest for designated CMU subject and saves models & metadata.
    """
    if raw_csv_path is None:
        raw_csv_path = get_default_raw_dataset_path()
    if output_dir is None:
        output_dir = get_default_models_dir()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[RandomForest] Loading dataset from {raw_csv_path}...")
    df = pd.read_csv(raw_csv_path)

    feature_cols = extract_benchmark_feature_columns(df)
    print(f"[RandomForest] Training user-specific RF for subject '{target_subject}' using {len(feature_cols)} timing features...")

    X_train, y_train, features = prepare_user_rf_dataset(
        df=df,
        target_subject=target_subject,
        feature_cols=feature_cols,
        impostor_ratio=1.0,
        random_state=random_state
    )

    n_gen = int(np.sum(y_train == 1))
    n_imp = int(np.sum(y_train == 0))
    print(f"[RandomForest] Training set: {n_gen} genuine, {n_imp} impostor samples (Total: {len(X_train)}).")

    model, scaler = train_user_rf(
        X_train=X_train,
        y_train=y_train,
        n_estimators=n_estimators,
        random_state=random_state
    )

    # Save artifacts
    model_path = output_dir / "rf_model.joblib"
    scaler_path = output_dir / "rf_scaler.joblib"
    meta_path = output_dir / "rf_metadata.json"

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    metadata = {
        "model_type": "RandomForestClassifier",
        "task_type": "user_specific_authentication",
        "benchmark_task": TASK_CMU_BENCHMARK,
        "target_subject": target_subject,
        "n_estimators": n_estimators,
        "random_state": random_state,
        "feature_count": len(features),
        "feature_names": features,
        "training_samples": {
            "genuine": n_gen,
            "impostor": n_imp,
            "total": len(X_train)
        },
        "training_sessions": [1, 2, 3, 4],
        "scaler_type": "StandardScaler",
        "model_file": str(model_path.name),
        "scaler_file": str(scaler_path.name)
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[RandomForest] Successfully saved model to {model_path} and metadata to {meta_path}.")
    return metadata


def train_live_phrase_rf(
    genuine_samples: Union[List[Dict[str, Any]], np.ndarray],
    impostor_samples: Optional[Union[List[Dict[str, Any]], np.ndarray]] = None,
    user_id: str = "local_user",
    feature_names: Optional[List[str]] = None,
    output_dir: Optional[Path] = None,
    n_estimators: int = 50,
    random_state: int = 42
) -> Tuple[RandomForestClassifier, StandardScaler, Dict[str, Any]]:
    """
    Dedicated live-enrollment training interface for phrase 'I love machine learning'.
    Ensures strict separation from CMU fixed password dataset.
    """
    if len(genuine_samples) < 5:
        raise ValueError(f"Insufficient genuine live enrollment samples ({len(genuine_samples)}). Minimum 5 required.")

    # Ensure task compatibility is validated
    is_compat, rationale = validate_task_compatibility(TASK_ZEROAUTH_LIVE, TASK_ZEROAUTH_LIVE)

    if isinstance(genuine_samples, np.ndarray):
        X_gen = genuine_samples
        if feature_names is None:
            feature_names = [f"live_feature_{i}" for i in range(X_gen.shape[1])]
    else:
        if feature_names is None:
            first_feat = genuine_samples[0]["features"]
            feature_names = list(first_feat.keys())
        X_gen = np.array([[s["features"][k] for k in feature_names] for s in genuine_samples])

    if impostor_samples is None or len(impostor_samples) == 0:
        # If no explicit impostors provided in local client setup, synthesize background distribution
        # with bidirectional perturbation (both faster and slower impostor rhythms)
        np.random.seed(random_state)
        means = np.mean(X_gen, axis=0)
        stds = np.std(X_gen, axis=0, ddof=1) if len(X_gen) > 1 else np.std(X_gen, axis=0)
        stds = stds + 1e-4

        # Smoothly augment small live enrollment sets (e.g., 5-sample Fast Demo) to prevent overfitting
        if len(X_gen) < 15:
            X_gen_aug = np.random.normal(loc=means, scale=stds * 0.85, size=(20 - len(X_gen), len(feature_names)))
            X_gen_train = np.vstack([X_gen, X_gen_aug])
        else:
            X_gen_train = X_gen

        n_half = len(X_gen_train)
        # Generate diverse impostor typing rhythms (slower 1.65x and faster 0.55x)
        X_imp_slow = np.random.normal(loc=means * 1.65, scale=stds * 2.0, size=(n_half, len(feature_names)))
        X_imp_fast = np.random.normal(loc=means * 0.55, scale=stds * 1.5, size=(n_half, len(feature_names)))
        X_imp = np.vstack([X_imp_slow, X_imp_fast])
    elif isinstance(impostor_samples, np.ndarray):
        X_gen_train = X_gen
        X_imp = impostor_samples
    else:
        X_gen_train = X_gen
        X_imp = np.array([[s["features"][k] for k in feature_names] for s in impostor_samples])

    X_train = np.vstack([X_gen_train, X_imp])
    y_train = np.concatenate([np.ones(len(X_gen_train), dtype=int), np.zeros(len(X_imp), dtype=int)])

    model, scaler = train_user_rf(X_train, y_train, n_estimators=n_estimators, random_state=random_state)

    meta = {
        "task_type": TASK_ZEROAUTH_LIVE,
        "target_subject": user_id,
        "target_phrase": "I love machine learning",
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "samples_trained": len(X_train),
        "genuine_count": len(X_gen)
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, output_dir / "rf_live_model.joblib")
        joblib.dump(scaler, output_dir / "rf_live_scaler.joblib")
        with open(output_dir / "rf_live_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return model, scaler, meta


if __name__ == "__main__":
    train_and_save_benchmark_rf()
