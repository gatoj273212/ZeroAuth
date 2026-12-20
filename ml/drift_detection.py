"""
ZeroAuth Machine Learning Module: Drift Detection Subsystem (Stage 7)
====================================================================
Implements real-time behavioural drift detection for keystroke dynamics.
Evaluates incoming typing samples against both the immutable Baseline Profile
and the active Adaptive Profile to classify behavioural motor shifts.

Drift Classification:
- NORMAL:     Motor pattern aligns closely with expected profile (within normal variance).
- DRIFT:      Gradual, systematic, and physiologically plausible behavioural shift
              (candidate for trust-verified adaptation).
- SUSPICIOUS: Abrupt, erratic, or extreme deviation exceeding trust boundaries,
              indicative of an impostor, mimicry, or profile poisoning attempt.

Architectural Principles:
- Computes feature-wise Z-scores against both profiles.
- Evaluates multidimensional normalized Mahalanobis-like deviation.
- Strictly bounds maximum distance from the immutable baseline anchor.
- Operates entirely on the local client agent without exposing timing vectors to server.
"""

import math
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np


class DriftStatus(str, Enum):
    """Enumeration of keystroke behavioural drift classifications."""
    NORMAL = "NORMAL"
    DRIFT = "DRIFT"
    SUSPICIOUS = "SUSPICIOUS"


class DriftDetector:
    """
    Evaluates keystroke dynamics feature vectors against baseline and adaptive profiles
    to detect motor drift, stability, or anomalous deviations.
    """

    def __init__(
        self,
        normal_max_deviation: float = 1.80,
        drift_max_deviation: float = 3.50,
        baseline_max_anchor: float = 4.00,
        single_feature_max_z: float = 4.50,
        epsilon: float = 1e-6
    ):
        """
        Args:
            normal_max_deviation: Maximum normalized Mahalanobis deviation considered NORMAL (<= 1.80 sigma).
            drift_max_deviation: Maximum normalized deviation for legitimate DRIFT (<= 3.50 sigma).
            baseline_max_anchor: Maximum allowed deviation from the immutable baseline profile (<= 4.00 sigma).
                                 Prevents cumulative creeping attacks from wandering arbitrarily far.
            single_feature_max_z: Maximum allowed single-feature Z-score before triggering SUSPICIOUS.
            epsilon: Numerical floor to prevent division by zero in zero-variance features.
        """
        self.normal_max_deviation = normal_max_deviation
        self.drift_max_deviation = drift_max_deviation
        self.baseline_max_anchor = baseline_max_anchor
        self.single_feature_max_z = single_feature_max_z
        self.epsilon = epsilon

    def compute_feature_z_scores(
        self,
        features: Dict[str, float],
        means: Dict[str, float],
        stds: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Computes signed Z-score for each feature:
        Z_i = (x_i - mu_i) / (sigma_i + epsilon)
        """
        z_scores = {}
        for feat_name, val in features.items():
            if feat_name in means and feat_name in stds:
                mu = means[feat_name]
                sigma = max(self.epsilon, stds[feat_name])
                z_scores[feat_name] = float((val - mu) / sigma)
        return z_scores

    def compute_normalized_deviation(
        self,
        features: Dict[str, float],
        means: Dict[str, float],
        stds: Dict[str, float]
    ) -> float:
        """
        Computes root-mean-squared normalized deviation (normalized Mahalanobis distance):
        D = sqrt( (1 / D) * sum( ((x_i - mu_i) / sigma_i)^2 ) )
        """
        z_sq_sum = 0.0
        count = 0
        for feat_name, val in features.items():
            if feat_name in means and feat_name in stds:
                mu = means[feat_name]
                sigma = max(self.epsilon, stds[feat_name])
                z = (val - mu) / sigma
                z_sq_sum += z * z
                count += 1
        if count == 0:
            return 0.0
        return float(math.sqrt(z_sq_sum / count))

    def evaluate_sample(
        self,
        features: Dict[str, float],
        adaptive_profile: Dict[str, Any],
        baseline_profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Evaluates a keystroke feature sample against both Adaptive and Baseline profiles.

        Args:
            features: Dictionary of extracted timing features.
            adaptive_profile: Active mutable adaptive profile containing 'means' and 'stds'.
            baseline_profile: Immutable baseline profile containing 'means' and 'stds'.

        Returns:
            Dictionary containing:
            - status: DriftStatus (NORMAL, DRIFT, SUSPICIOUS)
            - adaptive_deviation: float
            - baseline_deviation: float
            - feature_z_scores_adaptive: Dict[str, float]
            - feature_z_scores_baseline: Dict[str, float]
            - max_single_z_adaptive: float
            - max_single_z_baseline: float
            - is_adaptation_candidate: bool
            - rationale: str
        """
        ad_means = adaptive_profile.get("means", {})
        ad_stds = adaptive_profile.get("stds", {})
        base_means = baseline_profile.get("means", {})
        base_stds = baseline_profile.get("stds", {})

        # 1. Compute Z-scores against Adaptive and Baseline profiles
        z_adaptive = self.compute_feature_z_scores(features, ad_means, ad_stds)
        z_baseline = self.compute_feature_z_scores(features, base_means, base_stds)

        # 2. Compute aggregate normalized deviations
        dev_adaptive = self.compute_normalized_deviation(features, ad_means, ad_stds)
        dev_baseline = self.compute_normalized_deviation(features, base_means, base_stds)

        # 3. Peak feature deviations
        max_abs_z_adaptive = max((abs(z) for z in z_adaptive.values()), default=0.0)
        max_abs_z_baseline = max((abs(z) for z in z_baseline.values()), default=0.0)

        # Sort top drifting features
        top_drifting_features = sorted(
            z_adaptive.items(), key=lambda item: abs(item[1]), reverse=True
        )[:5]

        # 4. Drift Decision Logic
        status = DriftStatus.NORMAL
        is_adaptation_candidate = False
        rationale = ""

        # Check for SUSPICIOUS anomalies first
        if dev_baseline > self.baseline_max_anchor:
            status = DriftStatus.SUSPICIOUS
            rationale = (
                f"Baseline anchor violation: Sample deviates ({dev_baseline:.2f} sigma) from the "
                f"immutable baseline profile, exceeding anchor bound ({self.baseline_max_anchor:.2f} sigma). "
                "Creeping drift blocked; requires explicit trusted re-enrollment."
            )
        elif dev_adaptive > self.drift_max_deviation:
            status = DriftStatus.SUSPICIOUS
            rationale = (
                f"Abrupt deviation detected: Adaptive normalized distance ({dev_adaptive:.2f} sigma) "
                f"exceeds drift threshold ({self.drift_max_deviation:.2f} sigma). "
                "Possible impostor attack, robotic mimicry, or severe motor anomaly."
            )
        elif max_abs_z_adaptive > self.single_feature_max_z:
            status = DriftStatus.SUSPICIOUS
            peak_feat = top_drifting_features[0][0] if top_drifting_features else "unknown"
            rationale = (
                f"Severe isolated feature anomaly: Feature '{peak_feat}' has Z={max_abs_z_adaptive:.2f}, "
                f"exceeding single-feature threshold ({self.single_feature_max_z:.2f} sigma)."
            )
        # Check for legitimate gradual DRIFT
        elif dev_adaptive > self.normal_max_deviation:
            status = DriftStatus.DRIFT
            is_adaptation_candidate = True
            rationale = (
                f"Gradual behavioural drift detected: Adaptive distance is {dev_adaptive:.2f} sigma "
                f"(normal limit: {self.normal_max_deviation:.2f}, baseline distance: {dev_baseline:.2f} sigma). "
                "Consistent with natural motor adaptation (learning, fatigue, device change). "
                "Eligible for trust-verified profile update."
            )
        # Within NORMAL expected distribution
        else:
            status = DriftStatus.NORMAL
            is_adaptation_candidate = True
            rationale = (
                f"Normal behavioural stability: Adaptive distance is {dev_adaptive:.2f} sigma "
                f"(baseline distance: {dev_baseline:.2f} sigma). Well within expected typing variance."
            )

        return {
            "status": status.value,
            "adaptive_deviation": round(dev_adaptive, 4),
            "baseline_deviation": round(dev_baseline, 4),
            "max_single_z_adaptive": round(max_abs_z_adaptive, 4),
            "max_single_z_baseline": round(max_abs_z_baseline, 4),
            "feature_z_scores_adaptive": {k: round(v, 4) for k, v in z_adaptive.items()},
            "feature_z_scores_baseline": {k: round(v, 4) for k, v in z_baseline.items()},
            "top_drifting_features": [
                {"feature": f, "z_score": round(z, 4)} for f, z in top_drifting_features
            ],
            "is_adaptation_candidate": is_adaptation_candidate,
            "rationale": rationale
        }
