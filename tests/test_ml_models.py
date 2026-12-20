"""
Unit Tests for ZeroAuth Machine Learning Authentication Engine (Stage 6)
========================================================================
Tests cover:
1. User-specific Random Forest classification and probability generation.
2. User-specific One-Class SVM anomaly detection and calibrated scoring.
3. Strict StandardScaler isolation (fit exclusively on training sessions).
4. Hybrid decision consensus engine (Genuine, Suspicious, Rejected branches).
5. Disagreement handling (no raw score averaging).
6. Live-enrollment training interface with simulated 'I love machine learning' samples.
7. Biometric evaluation metrics (FAR, FRR, EER, ROC-AUC, confusion matrices).
8. Task compatibility guards between benchmark and live pipelines.
"""

import os
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from ml.train_random_forest import (
    prepare_user_rf_dataset,
    train_user_rf,
    save_rf_model,
    load_rf_model,
    train_live_phrase_rf
)
from ml.train_one_class_svm import (
    prepare_user_ocsvm_dataset,
    train_user_ocsvm,
    score_ocsvm_normalized,
    save_ocsvm_model,
    load_ocsvm_model,
    train_live_phrase_ocsvm
)
from ml.hybrid_decision import (
    HybridAuthenticationEngine,
    HybridAuthenticationDecision
)
from ml.evaluation import (
    calculate_biometric_rates,
    calculate_eer_and_auc,
    prepare_session_separated_test_data
)
from ml.feature_extraction import (
    TASK_CMU_BENCHMARK,
    TASK_ZEROAUTH_LIVE,
    validate_task_compatibility,
    CORE_BEHAVIOURAL_FEATURES
)


def _generate_synthetic_benchmark_df(
    subjects=("s002", "s003", "s004"),
    sessions=(1, 2, 3, 4, 5, 6),
    reps_per_session=10
) -> pd.DataFrame:
    """Creates a deterministic synthetic CMU-style timing dataset for unit testing."""
    np.random.seed(42)
    rows = []
    
    # Feature columns matching CMU DSL naming convention
    feature_names = [
        "H.period", "DD.period.t", "UD.period.t",
        "H.t", "DD.t.i", "UD.t.i",
        "H.i", "DD.i.e", "UD.i.e"
    ]
    
    for subj_idx, subj in enumerate(subjects):
        # Each subject has a distinct mean typing pattern
        base_dwell = 0.08 + subj_idx * 0.04
        base_flight = 0.12 + subj_idx * 0.05
        
        for sess in sessions:
            for rep in range(1, reps_per_session + 1):
                row = {
                    "subject": subj,
                    "sessionIndex": sess,
                    "rep": rep
                }
                for f in feature_names:
                    if f.startswith("H."):
                        row[f] = float(np.clip(np.random.normal(base_dwell, 0.01), 0.03, 0.35))
                    elif f.startswith("DD."):
                        row[f] = float(np.clip(np.random.normal(base_dwell + base_flight, 0.02), 0.05, 0.60))
                    elif f.startswith("UD."):
                        row[f] = float(np.clip(np.random.normal(base_flight, 0.015), -0.05, 0.50))
                rows.append(row)
                
    return pd.DataFrame(rows)


class TestRandomForestModel(unittest.TestCase):
    """Unit tests for user-specific Random Forest authentication."""

    def setUp(self):
        self.df = _generate_synthetic_benchmark_df()
        self.target_subject = "s002"

    def test_prepare_user_rf_dataset_session_split(self):
        """Verifies training samples come strictly from Sessions 1-4 and labels are correct."""
        X_train, y_train, feature_cols = prepare_user_rf_dataset(
            self.df, self.target_subject, impostor_ratio=1.0, random_state=42
        )
        
        # 4 sessions * 10 reps = 40 genuine samples for s002
        n_genuine = np.sum(y_train == 1)
        n_impostor = np.sum(y_train == 0)
        
        self.assertEqual(n_genuine, 40)
        self.assertEqual(n_impostor, 40)
        self.assertEqual(len(X_train), 80)
        self.assertTrue(all(f.startswith(("H.", "DD.", "UD.")) for f in feature_cols))

    def test_train_user_rf_output_and_scaling(self):
        """Verifies model training, probability generation, and fitted scaler properties."""
        X_train, y_train, feature_cols = prepare_user_rf_dataset(self.df, self.target_subject)
        model, scaler = train_user_rf(
            X_train, y_train, n_estimators=30, random_state=42
        )
        
        self.assertIsInstance(model, RandomForestClassifier)
        self.assertIsInstance(scaler, StandardScaler)
        
        # Predict on scaled training data
        X_train_scaled = scaler.transform(X_train)
        probs = model.predict_proba(X_train_scaled)[:, 1]
        
        self.assertEqual(len(probs), len(y_train))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
        
        # Genuine samples should have substantially higher probabilities on average than impostors
        mean_genuine_prob = np.mean(probs[y_train == 1])
        mean_impostor_prob = np.mean(probs[y_train == 0])
        self.assertGreater(mean_genuine_prob, mean_impostor_prob)
        self.assertGreater(mean_genuine_prob, 0.75)

    def test_rf_save_and_load(self):
        """Verifies joblib persistence and metadata preservation for Random Forest."""
        X_train, y_train, feature_cols = prepare_user_rf_dataset(self.df, self.target_subject)
        model, scaler = train_user_rf(
            X_train, y_train, n_estimators=20, random_state=42
        )
        meta = {
            "target_subject": self.target_subject,
            "feature_names": feature_cols,
            "task_type": TASK_CMU_BENCHMARK
        }
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            model_path, scaler_path = save_rf_model(model, scaler, meta, models_dir=tmp_path)
            
            loaded_model, loaded_scaler, loaded_meta = load_rf_model(models_dir=tmp_path)
            
            self.assertEqual(loaded_meta["target_subject"], self.target_subject)
            self.assertEqual(len(loaded_meta["feature_names"]), len(feature_cols))
            
            # Predictions from loaded model must match original identically
            X_scaled_orig = scaler.transform(X_train[:5])
            X_scaled_load = loaded_scaler.transform(X_train[:5])
            np.testing.assert_allclose(X_scaled_orig, X_scaled_load)
            np.testing.assert_allclose(
                model.predict_proba(X_scaled_orig),
                loaded_model.predict_proba(X_scaled_load)
            )

    def test_train_live_phrase_rf(self):
        """Verifies live-enrollment RF training on 'I love machine learning' phrase."""
        np.random.seed(42)
        n_features = len(CORE_BEHAVIOURAL_FEATURES)
        
        # Genuine samples: lower dwell / faster rhythm
        genuine_live = np.random.normal(loc=120.0, scale=10.0, size=(25, n_features))
        # Impostor samples: higher dwell / slower rhythm
        impostor_live = np.random.normal(loc=220.0, scale=25.0, size=(25, n_features))
        
        model, scaler, meta = train_live_phrase_rf(
            genuine_live, impostor_live, user_id="alice", n_estimators=20, random_state=42
        )
        
        self.assertEqual(meta["task_type"], TASK_ZEROAUTH_LIVE)
        self.assertEqual(meta["target_subject"], "alice")
        self.assertEqual(meta["n_features"], n_features)
        
        # Test sample evaluation
        test_genuine = scaler.transform(np.random.normal(loc=120.0, scale=10.0, size=(5, n_features)))
        probs = model.predict_proba(test_genuine)[:, 1]
        self.assertTrue(all(p > 0.60 for p in probs))


class TestOneClassSVMModel(unittest.TestCase):
    """Unit tests for user-specific One-Class SVM anomaly detection."""

    def setUp(self):
        self.df = _generate_synthetic_benchmark_df()
        self.target_subject = "s002"

    def test_prepare_user_ocsvm_dataset_genuine_only(self):
        """Verifies that OC-SVM dataset contains ONLY genuine samples from Sessions 1-4."""
        X_train_genuine, feature_cols = prepare_user_ocsvm_dataset(self.df, self.target_subject)
        
        # 4 sessions * 10 reps = 40 genuine samples for s002
        self.assertEqual(len(X_train_genuine), 40)
        self.assertTrue(all(f.startswith(("H.", "DD.", "UD.")) for f in feature_cols))

    def test_train_user_ocsvm_fit_and_anomaly_detection(self):
        """Verifies OC-SVM fitting, decision distances, and calibrated confidence scores."""
        X_train_genuine, feature_cols = prepare_user_ocsvm_dataset(self.df, self.target_subject)
        model, scaler, calib = train_user_ocsvm(
            X_train_genuine, kernel="rbf", nu=0.05, gamma="scale"
        )
        
        self.assertIsInstance(model, OneClassSVM)
        self.assertIsInstance(scaler, StandardScaler)
        self.assertIn("sigmoid_lambda", calib)
        
        # Training inliers should receive positive hyperplane distances
        preds, distances, confidences = score_ocsvm_normalized(model, scaler, X_train_genuine, calib)
        
        # Most genuine samples must have distance > 0 (inliers)
        positive_ratio = np.mean(distances > 0.0)
        self.assertGreaterEqual(positive_ratio, 0.70)
        
        # Calibrated scores must reside in [0, 1]
        self.assertTrue(all(0.0 <= s <= 1.0 for s in confidences))
        
        # Severe anomaly (e.g. 5x normal latency) must be flagged as outlier
        anomaly = np.array([X_train_genuine[0] * 5.0])
        _, anomaly_dist, anomaly_score = score_ocsvm_normalized(model, scaler, anomaly, calib)
        
        self.assertLess(anomaly_dist[0], 0.0)
        self.assertLess(anomaly_score[0], 0.50)

    def test_ocsvm_save_and_load(self):
        """Verifies joblib persistence for One-Class SVM."""
        X_train_genuine, feature_cols = prepare_user_ocsvm_dataset(self.df, self.target_subject)
        model, scaler, calib = train_user_ocsvm(X_train_genuine, nu=0.10)
        meta = {
            "target_subject": self.target_subject,
            "feature_names": feature_cols,
            "task_type": TASK_CMU_BENCHMARK
        }
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            model_path, scaler_path = save_ocsvm_model(model, scaler, meta, models_dir=tmp_path)
            
            loaded_model, loaded_scaler, loaded_meta = load_ocsvm_model(models_dir=tmp_path)
            
            self.assertEqual(loaded_meta["target_subject"], self.target_subject)
            X_scaled_orig = scaler.transform(X_train_genuine[:5])
            X_scaled_load = loaded_scaler.transform(X_train_genuine[:5])
            np.testing.assert_allclose(
                model.decision_function(X_scaled_orig),
                loaded_model.decision_function(X_scaled_load)
            )

    def test_train_live_phrase_ocsvm(self):
        """Verifies live-enrollment OC-SVM training on genuine live phrase samples."""
        np.random.seed(42)
        n_features = len(CORE_BEHAVIOURAL_FEATURES)
        genuine_live = np.random.normal(loc=150.0, scale=12.0, size=(25, n_features))
        
        model, scaler, meta = train_live_phrase_ocsvm(
            genuine_live, user_id="bob", nu=0.10
        )
        
        self.assertEqual(meta["task_type"], TASK_ZEROAUTH_LIVE)
        self.assertEqual(meta["target_subject"], "bob")
        
        # Evaluate normal sample vs anomaly
        test_normal = np.random.normal(loc=150.0, scale=12.0, size=(3, n_features))
        test_anomaly = np.random.normal(loc=400.0, scale=30.0, size=(3, n_features))
        
        _, _, normal_scores = score_ocsvm_normalized(model, scaler, test_normal, meta["calibration"])
        _, _, anomaly_scores = score_ocsvm_normalized(model, scaler, test_anomaly, meta["calibration"])
        
        self.assertGreater(np.mean(normal_scores), np.mean(anomaly_scores))


class TestHybridDecisionEngine(unittest.TestCase):
    """Unit tests for the dual-model consensus hybrid decision engine."""

    def setUp(self):
        self.engine = HybridAuthenticationEngine(
            rf_genuine_threshold=0.65,
            rf_reject_threshold=0.35,
            ocsvm_margin_threshold=0.0,
            ocsvm_boundary_epsilon=0.05
        )

    def test_genuine_consensus_branch(self):
        """When both RF and OC-SVM confidently agree on genuine, return GENUINE."""
        result = self.engine.evaluate_sample(
            rf_prob=0.88,
            ocsvm_decision=0.45,
            ocsvm_pred=1
        )
        self.assertEqual(result["decision"], HybridAuthenticationDecision.GENUINE)
        self.assertTrue(result["is_authenticated"])
        self.assertTrue(result["agreement"])
        self.assertIn("Dual consensus GENUINE", result["rationale"])
        self.assertGreater(result["confidence_score"], 0.65)

    def test_rejected_consensus_branch(self):
        """When both RF and OC-SVM agree on impostor/outlier, return REJECTED."""
        result = self.engine.evaluate_sample(
            rf_prob=0.15,
            ocsvm_decision=-0.35,
            ocsvm_pred=-1
        )
        self.assertEqual(result["decision"], HybridAuthenticationDecision.REJECTED)
        self.assertFalse(result["is_authenticated"])
        self.assertTrue(result["agreement"])
        self.assertIn("Dual consensus REJECTED", result["rationale"])
        self.assertGreater(result["confidence_score"], 0.60)

    def test_disagreement_rf_genuine_ocsvm_outlier(self):
        """When RF indicates Genuine but OC-SVM indicates Outlier, return SUSPICIOUS."""
        result = self.engine.evaluate_sample(
            rf_prob=0.82,
            ocsvm_decision=-0.25,
            ocsvm_pred=-1
        )
        self.assertEqual(result["decision"], HybridAuthenticationDecision.SUSPICIOUS)
        self.assertFalse(result["is_authenticated"])
        self.assertFalse(result["agreement"])
        self.assertIn("DISAGREEMENT", result["rationale"])

    def test_disagreement_rf_impostor_ocsvm_inlier(self):
        """When RF indicates Impostor but OC-SVM indicates Inlier, return SUSPICIOUS."""
        result = self.engine.evaluate_sample(
            rf_prob=0.20,
            ocsvm_decision=0.30,
            ocsvm_pred=1
        )
        self.assertEqual(result["decision"], HybridAuthenticationDecision.SUSPICIOUS)
        self.assertFalse(result["is_authenticated"])
        self.assertFalse(result["agreement"])
        self.assertIn("DISAGREEMENT", result["rationale"])

    def test_ambiguous_boundary_returns_suspicious(self):
        """When either score is inside the uncertain boundary zone, return SUSPICIOUS."""
        # RF is borderline (e.g., 0.50)
        result1 = self.engine.evaluate_sample(
            rf_prob=0.50,
            ocsvm_decision=0.20,
            ocsvm_pred=1
        )
        self.assertEqual(result1["decision"], HybridAuthenticationDecision.SUSPICIOUS)
        self.assertFalse(result1["agreement"])

        # OC-SVM is within epsilon margin (e.g. decision = 0.01)
        result2 = self.engine.evaluate_sample(
            rf_prob=0.75,
            ocsvm_decision=0.01,
            ocsvm_pred=1
        )
        self.assertEqual(result2["decision"], HybridAuthenticationDecision.SUSPICIOUS)

    def test_no_raw_score_averaging(self):
        """
        Confirms engine does NOT perform a naive arithmetic mean of incomparable raw scores.
        If an engine naively averaged RF prob (0.90) and raw OC-SVM margin (-0.50),
        it would compute (0.90 + (-0.50)) / 2 = 0.20, which has no mathematical basis.
        """
        result = self.engine.evaluate_sample(rf_prob=0.90, ocsvm_decision=-0.50, ocsvm_pred=-1)
        self.assertEqual(result["decision"], HybridAuthenticationDecision.SUSPICIOUS)
        self.assertFalse(result["is_authenticated"])

    def test_evaluate_batch(self):
        """Verifies vector batch evaluation consistency across all decision branches."""
        rf_probs = np.array([0.90, 0.10, 0.85, 0.50])
        ocsvm_decisions = np.array([0.30, -0.30, -0.20, 0.20])
        
        batch_results = self.engine.evaluate_batch(rf_probs, ocsvm_decisions)
        
        decisions = [r["decision"] for r in batch_results]
        self.assertEqual(decisions[0], HybridAuthenticationDecision.GENUINE)
        self.assertEqual(decisions[1], HybridAuthenticationDecision.REJECTED)
        self.assertEqual(decisions[2], HybridAuthenticationDecision.SUSPICIOUS)
        self.assertEqual(decisions[3], HybridAuthenticationDecision.SUSPICIOUS)
        
        # Count check
        self.assertEqual(decisions.count(HybridAuthenticationDecision.GENUINE), 1)
        self.assertEqual(decisions.count(HybridAuthenticationDecision.REJECTED), 1)
        self.assertEqual(decisions.count(HybridAuthenticationDecision.SUSPICIOUS), 2)


class TestBiometricEvaluationMetrics(unittest.TestCase):
    """Unit tests for biometric verification rate calculations and EER computation."""

    def test_calculate_biometric_rates_perfect(self):
        """Verifies FAR=0, FRR=0, Precision=1, Recall=1 for perfect classification."""
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_pred = np.array([1, 1, 1, 0, 0, 0])
        
        metrics = calculate_biometric_rates(y_true, y_pred)
        
        self.assertEqual(metrics["far"], 0.0)
        self.assertEqual(metrics["frr"], 0.0)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall_tar"], 1.0)
        self.assertEqual(metrics["f1_score"], 1.0)
        self.assertEqual(metrics["confusion_matrix"]["fp"], 0)
        self.assertEqual(metrics["confusion_matrix"]["fn"], 0)

    def test_calculate_biometric_rates_with_errors(self):
        """Verifies accurate FAR and FRR calculations with known false accepts and rejects."""
        # 4 genuine, 4 impostors
        # 1 genuine rejected (FN=1) -> FRR = 1/4 = 0.25
        # 1 impostor accepted (FP=1) -> FAR = 1/4 = 0.25
        y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
        
        metrics = calculate_biometric_rates(y_true, y_pred)
        
        self.assertAlmostEqual(metrics["far"], 0.25, places=4)
        self.assertAlmostEqual(metrics["frr"], 0.25, places=4)
        self.assertAlmostEqual(metrics["accuracy"], 0.75, places=4)
        self.assertEqual(metrics["confusion_matrix"]["tp"], 3)
        self.assertEqual(metrics["confusion_matrix"]["fn"], 1)
        self.assertEqual(metrics["confusion_matrix"]["fp"], 1)
        self.assertEqual(metrics["confusion_matrix"]["tn"], 3)

    def test_calculate_eer_and_auc(self):
        """Verifies EER and ROC-AUC computation on separated score distributions."""
        y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        # Perfectly separated scores: genuine ~ 0.8-0.9, impostor ~ 0.1-0.2
        y_scores = np.array([0.95, 0.90, 0.85, 0.80, 0.20, 0.15, 0.10, 0.05])
        
        eer, eer_threshold, roc_auc = calculate_eer_and_auc(y_true, y_scores)
        
        self.assertAlmostEqual(eer, 0.0, places=3)
        self.assertAlmostEqual(roc_auc, 1.0, places=3)
        self.assertTrue(0.20 <= eer_threshold <= 0.80)

    def test_task_compatibility_guard(self):
        """Verifies task compatibility checks prevent mixing CMU and live models."""
        # Valid cases
        is_compat1, _ = validate_task_compatibility(TASK_CMU_BENCHMARK, TASK_CMU_BENCHMARK)
        is_compat2, _ = validate_task_compatibility(TASK_ZEROAUTH_LIVE, TASK_ZEROAUTH_LIVE)
        self.assertTrue(is_compat1)
        self.assertTrue(is_compat2)
        
        # Mismatched tasks must return False with explanatory rationale
        is_compat3, rationale3 = validate_task_compatibility(TASK_CMU_BENCHMARK, TASK_ZEROAUTH_LIVE)
        self.assertFalse(is_compat3)
        self.assertIn("INCOMPATIBILITY", rationale3)
        
        is_compat4, rationale4 = validate_task_compatibility(TASK_ZEROAUTH_LIVE, TASK_CMU_BENCHMARK)
        self.assertFalse(is_compat4)


if __name__ == "__main__":
    unittest.main()
