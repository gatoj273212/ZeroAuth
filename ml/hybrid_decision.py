"""
ZeroAuth Machine Learning Module: Hybrid Authentication Decision Engine
=======================================================================
Combines outputs from the user-specific Random Forest classifier and
One-Class SVM anomaly detector using consensus gating and disagreement detection.

Mathematical Invariants:
- Never directly averages incomparable raw model scores (probabilities vs. hyperplane margins).
- Implements dual-model consensus verification:
  * GENUINE: Both models confidently agree the sample belongs to the genuine user.
  * REJECTED: Both models confidently agree the sample is an impostor / anomaly.
  * SUSPICIOUS: The models disagree, or either model score falls into the ambiguous boundary band.
- If model outputs disagree, strictly returns an uncertain (SUSPICIOUS) result.
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np


class HybridAuthenticationDecision:
    """Enumeration of hybrid decision outcomes."""
    GENUINE = "GENUINE"
    SUSPICIOUS = "SUSPICIOUS"
    REJECTED = "REJECTED"


class HybridAuthenticationEngine:
    """
    Combines Random Forest (discriminative) and One-Class SVM (support envelope)
    models for robust biometric decision making.
    """

    def __init__(
        self,
        rf_genuine_threshold: float = 0.65,
        rf_reject_threshold: float = 0.35,
        ocsvm_margin_threshold: float = 0.0,
        ocsvm_boundary_epsilon: float = 0.05
    ):
        """
        Args:
            rf_genuine_threshold: Minimum RF probability for high-confidence genuine verdict.
            rf_reject_threshold: Maximum RF probability for high-confidence impostor verdict.
            ocsvm_margin_threshold: Decision boundary for OC-SVM (0.0 corresponds to separating hyperplane).
            ocsvm_boundary_epsilon: Ambiguity buffer around OC-SVM boundary (|d| < eps considered boundary).
        """
        self.rf_genuine_threshold = rf_genuine_threshold
        self.rf_reject_threshold = rf_reject_threshold
        self.ocsvm_margin_threshold = ocsvm_margin_threshold
        self.ocsvm_boundary_epsilon = ocsvm_boundary_epsilon

    def evaluate_sample(
        self,
        rf_prob: float,
        ocsvm_decision: float,
        ocsvm_pred: int = 1,
        ocsvm_calib_score: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Evaluates a single sample's model outputs.

        Args:
            rf_prob: Random Forest probability P(Genuine | x) in [0, 1].
            ocsvm_decision: Signed geometric distance d(x) to OC-SVM separating hyperplane.
            ocsvm_pred: Binary prediction from OC-SVM (+1 = inlier, -1 = outlier).
            ocsvm_calib_score: Optional sigmoid-calibrated OC-SVM confidence in [0, 1].

        Returns:
            Dictionary containing 'decision', 'is_authenticated', 'agreement',
            'confidence_score', and detailed breakdown.
        """
        # Calibrate OC-SVM if not provided
        if ocsvm_calib_score is None:
            # Standard logistic sigmoid centered at boundary
            ocsvm_calib_score = float(1.0 / (1.0 + np.exp(-2.0 * ocsvm_decision)))

        # 1. Classify Random Forest verdict
        if rf_prob >= self.rf_genuine_threshold:
            rf_verdict = "GENUINE"
        elif rf_prob <= self.rf_reject_threshold:
            rf_verdict = "IMPOSTOR"
        else:
            rf_verdict = "UNCERTAIN"

        # 2. Classify One-Class SVM verdict
        if ocsvm_decision > (self.ocsvm_margin_threshold + self.ocsvm_boundary_epsilon):
            ocsvm_verdict = "INLIER"
        elif ocsvm_decision < (self.ocsvm_margin_threshold - self.ocsvm_boundary_epsilon):
            ocsvm_verdict = "OUTLIER"
        else:
            ocsvm_verdict = "BOUNDARY"

        # 3. Evaluate Dual-Model Consensus & Disagreement
        decision = HybridAuthenticationDecision.SUSPICIOUS
        agreement = False
        rationale = ""

        # Case 1: Both models confidently agree GENUINE
        if rf_verdict == "GENUINE" and ocsvm_verdict == "INLIER":
            decision = HybridAuthenticationDecision.GENUINE
            agreement = True
            # Conservative confidence: geometric mean of calibrated scores
            confidence = float(np.sqrt(rf_prob * ocsvm_calib_score))
            rationale = (
                f"Dual consensus GENUINE. Random Forest probability ({rf_prob:.2%}) and "
                f"One-Class SVM support margin (+{ocsvm_decision:.3f}) both confirm genuine typist."
            )

        # Case 2: Both models confidently agree REJECTED
        elif rf_verdict == "IMPOSTOR" and ocsvm_verdict == "OUTLIER":
            decision = HybridAuthenticationDecision.REJECTED
            agreement = True
            confidence = float(np.sqrt((1.0 - rf_prob) * (1.0 - ocsvm_calib_score)))
            rationale = (
                f"Dual consensus REJECTED. Random Forest ({rf_prob:.2%}) and "
                f"One-Class SVM margin ({ocsvm_decision:.3f}) both confirm impostor anomaly."
            )

        # Case 3: Models DISAGREE -> Return uncertain/suspicious result
        elif (rf_verdict == "GENUINE" and ocsvm_verdict == "OUTLIER") or (rf_prob >= 0.50 and ocsvm_decision < 0.0):
            decision = HybridAuthenticationDecision.SUSPICIOUS
            agreement = False
            confidence = float(min(rf_prob, ocsvm_calib_score))
            rationale = (
                f"Model DISAGREEMENT (Suspicious): Random Forest indicates genuine typist ({rf_prob:.2%}), "
                f"but One-Class SVM flags an out-of-distribution anomaly (margin: {ocsvm_decision:.3f}). "
                "Possible credential mimicry, high cognitive load, or environmental disruption."
            )

        elif (rf_verdict == "IMPOSTOR" and ocsvm_verdict == "INLIER") or (rf_prob < 0.50 and ocsvm_decision >= 0.0):
            decision = HybridAuthenticationDecision.SUSPICIOUS
            agreement = False
            confidence = float(min(1.0 - rf_prob, ocsvm_calib_score))
            rationale = (
                f"Model DISAGREEMENT (Suspicious): One-Class SVM indicates normal inlier distribution (+{ocsvm_decision:.3f}), "
                f"but Random Forest discriminates sample as impostor ({rf_prob:.2%}). "
                "Typist shares general cadence but exhibits conflicting feature patterns."
            )

        # Case 4: Ambiguous boundary region in either model
        else:
            decision = HybridAuthenticationDecision.SUSPICIOUS
            agreement = False
            confidence = float(0.50)
            rationale = (
                f"Model UNCERTAINTY (Suspicious): Model scores fall in ambiguous boundary zone "
                f"(RF prob: {rf_prob:.2%}, OC-SVM margin: {ocsvm_decision:.3f}). "
                "Prompts for re-authentication challenge."
            )

        return {
            "decision": decision,
            "is_authenticated": (decision == HybridAuthenticationDecision.GENUINE),
            "agreement": agreement,
            "confidence_score": round(confidence, 4),
            "rf": {
                "probability": round(float(rf_prob), 4),
                "verdict": rf_verdict
            },
            "ocsvm": {
                "decision_distance": round(float(ocsvm_decision), 4),
                "prediction": int(ocsvm_pred),
                "calibrated_score": round(float(ocsvm_calib_score), 4),
                "verdict": ocsvm_verdict
            },
            "rationale": rationale
        }

    def evaluate_batch(
        self,
        rf_probs: np.ndarray,
        ocsvm_decisions: np.ndarray,
        ocsvm_preds: Optional[np.ndarray] = None,
        ocsvm_calib_scores: Optional[np.ndarray] = None
    ) -> List[Dict[str, Any]]:
        """Evaluates an array of samples through the hybrid decision engine."""
        n = len(rf_probs)
        results = []
        for i in range(n):
            rf_p = float(rf_probs[i])
            oc_d = float(ocsvm_decisions[i])
            oc_p = int(ocsvm_preds[i]) if ocsvm_preds is not None else (1 if oc_d >= 0 else -1)
            oc_c = float(ocsvm_calib_scores[i]) if ocsvm_calib_scores is not None else None

            res = self.evaluate_sample(rf_p, oc_d, oc_p, oc_c)
            results.append(res)
        return results
