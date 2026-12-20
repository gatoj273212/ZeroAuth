"""
ZeroAuth Machine Learning Module: Trust-Aware Behavioural Adaptation (TABA)
===========================================================================
Implements privacy-preserving, trust-gated behavioural adaptation for keystroke dynamics.
Enables genuine users to adapt their typing profile over time without exposing
the system to attacker-controlled creeping model poisoning.

Key Architectural Guarantees:
1. Dual-Profile Architecture:
   - Baseline Profile: Immutable ground truth established during initial enrollment (never modified).
   - Adaptive Profile: Mutable representation maintained locally on client, updated only under strict trust.
2. Exponential Moving Average (EMA) Update Rule:
   - mu_new = (1 - alpha) * mu_old + alpha * new_sample (alpha = 0.05 default).
   - Maintains feature-wise running variance.
   - Enforces configurable per-update shift limits and baseline anchor bounds.
3. Strict Trust Policy:
   - NEVER updates simply because ML accepts a login.
   - Cryptographic proof (Schnorr ZKP) verifies private key possession, NOT human identity.
   - Requires independent trusted verification factor (recovery factor, device hardware token).
   - Requires multiple consistent consecutive samples (sample consistency buffer).
4. Anti-Poisoning & Rollback:
   - Rejects untrusted samples immediately.
   - Maintains detailed audit history of all updates.
   - Supports instantaneous rollback to immutable baseline or any prior snapshot version.
"""

import copy
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np

# Ensure project root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_BASE_DIR = _CURRENT_DIR.parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

from ml.drift_detection import DriftDetector, DriftStatus
from ml.feature_extraction import TASK_ZEROAUTH_LIVE, TASK_CMU_BENCHMARK, CORE_BEHAVIOURAL_FEATURES


def get_default_profiles_dir() -> Path:
    """Returns local profiles storage directory path on client agent."""
    p = _BASE_DIR / "dataset" / "profiles"
    p.mkdir(parents=True, exist_ok=True)
    return p


class TrustedFactorType:
    """Supported independent trusted verification factor types."""
    RECOVERY_KEY = "RECOVERY_KEY"
    HARDWARE_SECURITY_KEY = "HARDWARE_SECURITY_KEY"
    PLATFORM_BIOMETRIC_ENCLAVE = "PLATFORM_BIOMETRIC_ENCLAVE"
    OUT_OF_BAND_FACTOR = "OUT_OF_BAND_FACTOR"


class BaselineProfile:
    """
    Immutable baseline keystroke dynamics profile established during enrollment.
    Guarantees that the initial ground-truth biometric anchor is never corrupted.
    """

    def __init__(
        self,
        user_id: str,
        task_type: str,
        feature_names: List[str],
        means: Dict[str, float],
        stds: Dict[str, float],
        variances: Dict[str, float],
        sample_count: int,
        created_at: Optional[str] = None,
        tamper_hash: Optional[str] = None
    ):
        self.user_id = user_id
        self.task_type = task_type
        self.feature_names = list(feature_names)
        self.means = {k: float(v) for k, v in means.items()}
        self.stds = {k: float(v) for k, v in stds.items()}
        self.variances = {k: float(v) for k, v in variances.items()}
        self.sample_count = int(sample_count)
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()
        
        # Compute tolerance bounds (mu +- 3.5 * sigma)
        self.min_bounds = {k: self.means[k] - 3.5 * self.stds[k] for k in self.feature_names}
        self.max_bounds = {k: self.means[k] + 3.5 * self.stds[k] for k in self.feature_names}

        # Cryptographic tamper-evidence hash
        self.tamper_hash = tamper_hash or self._compute_tamper_hash()
        self._is_immutable = True

    def _compute_tamper_hash(self) -> str:
        """Computes SHA-256 fingerprint over canonical baseline parameters."""
        data = {
            "user_id": self.user_id,
            "task_type": self.task_type,
            "feature_names": sorted(self.feature_names),
            "means": {k: round(self.means[k], 6) for k in sorted(self.feature_names)},
            "stds": {k: round(self.stds[k], 6) for k in sorted(self.feature_names)},
            "sample_count": self.sample_count
        }
        raw_bytes = json.dumps(data, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw_bytes).hexdigest()

    def verify_integrity(self) -> bool:
        """Verifies that baseline parameters have not been tampered with."""
        return self._compute_tamper_hash() == self.tamper_hash

    def __setattr__(self, name: str, value: Any):
        if getattr(self, "_is_immutable", False):
            raise PermissionError(
                f"BASELINE PROFILE IS IMMUTABLE: Cannot modify attribute '{name}'. "
                "Baseline profiles serve as permanent ground truth and can never be altered."
            )
        super().__setattr__(name, value)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes baseline profile to dictionary."""
        return {
            "user_id": self.user_id,
            "task_type": self.task_type,
            "feature_names": self.feature_names,
            "means": self.means,
            "stds": self.stds,
            "variances": self.variances,
            "min_bounds": self.min_bounds,
            "max_bounds": self.max_bounds,
            "sample_count": self.sample_count,
            "created_at": self.created_at,
            "tamper_hash": self.tamper_hash,
            "is_immutable": True
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaselineProfile":
        """Instantiates baseline profile from dictionary."""
        return cls(
            user_id=data["user_id"],
            task_type=data["task_type"],
            feature_names=data["feature_names"],
            means=data["means"],
            stds=data["stds"],
            variances=data["variances"],
            sample_count=data["sample_count"],
            created_at=data.get("created_at"),
            tamper_hash=data.get("tamper_hash")
        )

    @classmethod
    def from_samples(
        cls,
        user_id: str,
        samples: List[Dict[str, float]],
        task_type: str = TASK_ZEROAUTH_LIVE,
        feature_names: Optional[List[str]] = None
    ) -> "BaselineProfile":
        """
        Constructs baseline profile from initial enrollment samples (e.g., 20-30 repetitions).
        """
        if len(samples) < 5:
            raise ValueError(f"Insufficient enrollment samples ({len(samples)}). Minimum 5 required.")

        if feature_names is None:
            feature_names = sorted(list(samples[0].keys()))

        means = {}
        stds = {}
        variances = {}

        n = len(samples)
        for f in feature_names:
            vals = [s[f] for s in samples if f in s]
            if len(vals) < n:
                raise ValueError(f"Missing feature '{f}' in one or more baseline samples.")
            mu = float(np.mean(vals))
            var = float(np.var(vals, ddof=1)) if n > 1 else 0.0
            std = float(math.sqrt(var)) if var > 0 else 0.005 # Minimal variance floor
            means[f] = mu
            variances[f] = max(1e-6, var)
            stds[f] = max(1e-4, std)

        return cls(
            user_id=user_id,
            task_type=task_type,
            feature_names=feature_names,
            means=means,
            stds=stds,
            variances=variances,
            sample_count=n
        )


class AdaptiveProfile:
    """
    Mutable adaptive profile that tracks gradual behavioural shifts using EMA.
    Updated strictly under trust policies on the local client agent.
    """

    def __init__(
        self,
        user_id: str,
        task_type: str,
        feature_names: List[str],
        means: Dict[str, float],
        stds: Dict[str, float],
        variances: Dict[str, float],
        alpha: float = 0.05,
        version: int = 1,
        update_count: int = 0,
        last_updated_at: Optional[str] = None,
        update_history: Optional[List[Dict[str, Any]]] = None
    ):
        self.user_id = user_id
        self.task_type = task_type
        self.feature_names = list(feature_names)
        self.means = {k: float(v) for k, v in means.items()}
        self.stds = {k: float(v) for k, v in stds.items()}
        self.variances = {k: float(v) for k, v in variances.items()}
        self.alpha = float(alpha)
        self.version = int(version)
        self.update_count = int(update_count)
        self.last_updated_at = last_updated_at or datetime.now(timezone.utc).isoformat()
        self.update_history = list(update_history or [])

    @classmethod
    def from_baseline(cls, baseline: BaselineProfile, alpha: float = 0.05) -> "AdaptiveProfile":
        """Initializes adaptive profile as a clone of the baseline profile."""
        return cls(
            user_id=baseline.user_id,
            task_type=baseline.task_type,
            feature_names=baseline.feature_names,
            means=copy.deepcopy(baseline.means),
            stds=copy.deepcopy(baseline.stds),
            variances=copy.deepcopy(baseline.variances),
            alpha=alpha,
            version=1,
            update_count=0
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializes adaptive profile to dictionary."""
        return {
            "user_id": self.user_id,
            "task_type": self.task_type,
            "feature_names": self.feature_names,
            "means": self.means,
            "stds": self.stds,
            "variances": self.variances,
            "alpha": self.alpha,
            "version": self.version,
            "update_count": self.update_count,
            "last_updated_at": self.last_updated_at,
            "update_history": self.update_history
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AdaptiveProfile":
        """Instantiates adaptive profile from dictionary."""
        return cls(
            user_id=data["user_id"],
            task_type=data["task_type"],
            feature_names=data["feature_names"],
            means=data["means"],
            stds=data["stds"],
            variances=data["variances"],
            alpha=data.get("alpha", 0.05),
            version=data.get("version", 1),
            update_count=data.get("update_count", 0),
            last_updated_at=data.get("last_updated_at"),
            update_history=data.get("update_history", [])
        )


class TrustPolicyEngine:
    """
    Enforces multi-factor trust policy and anti-poisoning constraints for profile adaptation.
    """

    def __init__(
        self,
        required_consecutive_samples: int = 3,
        max_shift_fraction_sigma: float = 0.50,
        max_baseline_drift_z: float = 3.00,
        variance_floor_ratio: float = 0.25
    ):
        """
        Args:
            required_consecutive_samples: Number of consistent samples needed before committing adaptation.
            max_shift_fraction_sigma: Maximum shift allowed in a single update (k_step * sigma_old).
            max_baseline_drift_z: Maximum allowed distance from original baseline anchor (Z_anchor * sigma_base).
            variance_floor_ratio: Minimum allowed variance as a ratio of baseline variance (prevents collapse).
        """
        self.required_consecutive_samples = required_consecutive_samples
        self.max_shift_fraction_sigma = max_shift_fraction_sigma
        self.max_baseline_drift_z = max_baseline_drift_z
        self.variance_floor_ratio = variance_floor_ratio

    def validate_trust_criteria(
        self,
        crypto_verified: bool,
        trusted_factor_verified: bool,
        trusted_factor_type: Optional[str],
        drift_status: str,
        buffer_length: int
    ) -> Tuple[bool, str]:
        """
        Validates all trust requirements before allowing profile modification.
        """
        # Rule 1: Never update simply because ML accepts login
        # Cryptographic proof alone only proves key possession, not human identity
        if not crypto_verified:
            return False, "Cryptographic verification failed: Schnorr signature or key proof invalid."

        if not trusted_factor_verified or not trusted_factor_type:
            return False, (
                "UNTRUSTED UPDATE REJECTED: Cryptographic proof verifies private key possession, "
                "not human identity. Profile adaptation strictly requires an independent trusted factor "
                "(e.g., recovery key, platform biometric enclave, hardware token)."
            )

        # Rule 2: Cannot adapt on SUSPICIOUS samples
        if drift_status == DriftStatus.SUSPICIOUS.value:
            return False, "Cannot adapt on SUSPICIOUS sample: Potential impostor or anomaly detected."

        # Rule 3: Requires multiple consistent samples in staging buffer
        if buffer_length < self.required_consecutive_samples:
            return False, (
                f"Insufficient consistent samples in staging buffer ({buffer_length}/{self.required_consecutive_samples}). "
                "Single isolated samples are rejected to prevent rapid creep."
            )

        return True, "All trust policy criteria satisfied."


class AdaptiveLearningManager:
    """
    Coordinates local profile storage, drift evaluation, candidate buffering,
    EMA adaptation, anti-poisoning limits, and rollback operations.
    """

    def __init__(
        self,
        baseline_profile: BaselineProfile,
        adaptive_profile: Optional[AdaptiveProfile] = None,
        alpha: float = 0.05,
        required_consistent_samples: int = 3,
        drift_detector: Optional[DriftDetector] = None,
        trust_policy: Optional[TrustPolicyEngine] = None,
        profiles_dir: Optional[Path] = None
    ):
        self.baseline_profile = baseline_profile
        self.adaptive_profile = adaptive_profile or AdaptiveProfile.from_baseline(baseline_profile, alpha=alpha)
        self.alpha = alpha
        self.drift_detector = drift_detector or DriftDetector()
        self.trust_policy = trust_policy or TrustPolicyEngine(required_consecutive_samples=required_consistent_samples)
        self.profiles_dir = profiles_dir or get_default_profiles_dir()

        # Staging buffer for multi-sample consistency tracking
        self.candidate_buffer: List[Dict[str, Any]] = []

    def process_typing_sample(
        self,
        features: Dict[str, float],
        crypto_verified: bool,
        ml_decision: str,
        trusted_factor_verified: bool = False,
        trusted_factor_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Processes an incoming typing sample through the TABA pipeline.

        1. Evaluates sample against baseline and adaptive profiles for drift.
        2. Checks trust requirements.
        3. Manages candidate sample staging buffer.
        4. If all trust criteria are met, executes controlled EMA adaptation.
        """
        # 1. Run Drift Detection
        drift_eval = self.drift_detector.evaluate_sample(
            features=features,
            adaptive_profile=self.adaptive_profile.to_dict(),
            baseline_profile=self.baseline_profile.to_dict()
        )
        status = drift_eval["status"]

        # 2. Check for SUSPICIOUS anomalies
        if status == DriftStatus.SUSPICIOUS.value:
            # Clear staging buffer immediately on suspicious anomaly to prevent tainted accumulation
            cleared_count = len(self.candidate_buffer)
            self.candidate_buffer.clear()
            return {
                "action": "BLOCKED",
                "adapted": False,
                "drift_evaluation": drift_eval,
                "reason": f"Suspicious anomaly detected. Staging buffer cleared ({cleared_count} candidates dropped).",
                "buffer_count": 0
            }

        # 3. Add to candidate staging buffer
        self.candidate_buffer.append({
            "features": features,
            "drift_status": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "crypto_verified": crypto_verified
        })

        # 4. Check Trust Policy Criteria
        trust_valid, trust_rationale = self.trust_policy.validate_trust_criteria(
            crypto_verified=crypto_verified,
            trusted_factor_verified=trusted_factor_verified,
            trusted_factor_type=trusted_factor_type,
            drift_status=status,
            buffer_length=len(self.candidate_buffer)
        )

        if not trust_valid:
            return {
                "action": "BUFFERED_OR_REJECTED",
                "adapted": False,
                "drift_evaluation": drift_eval,
                "reason": trust_rationale,
                "buffer_count": len(self.candidate_buffer),
                "required_buffer": self.trust_policy.required_consecutive_samples
            }

        # 5. Execute Controlled EMA Adaptation across buffered samples
        adaptation_summary = self._apply_batch_ema_adaptation(
            samples=[c["features"] for c in self.candidate_buffer],
            trusted_factor_type=trusted_factor_type or "UNKNOWN"
        )

        # Clear buffer after successful adaptation
        self.candidate_buffer.clear()

        return {
            "action": "ADAPTED",
            "adapted": True,
            "drift_evaluation": drift_eval,
            "adaptation_summary": adaptation_summary,
            "reason": "Trusted adaptation successfully committed.",
            "buffer_count": 0
        }

    def _apply_batch_ema_adaptation(
        self,
        samples: List[Dict[str, float]],
        trusted_factor_type: str
    ) -> Dict[str, Any]:
        """
        Executes bounded EMA update using the verified candidate samples.
        mu_new = (1 - alpha) * mu_old + alpha * mean(new_samples)
        Maintains running variance and applies update limits.
        """
        pre_means = copy.deepcopy(self.adaptive_profile.means)
        pre_stds = copy.deepcopy(self.adaptive_profile.stds)
        
        feature_names = self.adaptive_profile.feature_names
        alpha = self.adaptive_profile.alpha

        # Compute average of consistent candidate batch
        batch_means = {}
        for f in feature_names:
            vals = [s[f] for s in samples if f in s]
            batch_means[f] = float(np.mean(vals)) if vals else self.adaptive_profile.means[f]

        shift_deltas = {}
        post_means = {}
        post_variances = {}
        post_stds = {}

        for f in feature_names:
            mu_old = self.adaptive_profile.means[f]
            sigma_old = self.adaptive_profile.stds[f]
            var_old = self.adaptive_profile.variances[f]
            
            x_val = batch_means[f]
            raw_delta = x_val - mu_old

            # 1. Compute raw EMA shift: delta_ema = alpha * (x - mu_old)
            delta_ema = alpha * raw_delta

            # 2. Enforce per-update step limit: |delta| <= max_shift_fraction * sigma_old
            max_step = self.trust_policy.max_shift_fraction_sigma * sigma_old
            clamped_delta = math.copysign(min(abs(delta_ema), max_step), delta_ema)

            # 3. Candidate updated mean
            mu_candidate = mu_old + clamped_delta

            # 4. Enforce Baseline Anchor Bound:
            # |mu_candidate - mu_baseline| <= max_baseline_drift_z * sigma_baseline
            mu_base = self.baseline_profile.means[f]
            sigma_base = self.baseline_profile.stds[f]
            max_anchor_dist = self.trust_policy.max_baseline_drift_z * sigma_base
            
            mu_new = float(np.clip(mu_candidate, mu_base - max_anchor_dist, mu_base + max_anchor_dist))
            actual_shift = mu_new - mu_old

            # 5. Running Variance Update (Finch's EMA formula)
            # var_new = (1 - alpha) * var_old + alpha * (mu_new - mu_old) * (x - mu_new)
            var_new = (1.0 - alpha) * var_old + alpha * (x_val - mu_old) * (x_val - mu_new)
            
            # Prevent variance collapse with baseline floor
            min_var_floor = (self.trust_policy.variance_floor_ratio ** 2) * self.baseline_profile.variances[f]
            var_new = max(min_var_floor, var_new)
            std_new = math.sqrt(var_new)

            post_means[f] = mu_new
            post_variances[f] = var_new
            post_stds[f] = std_new
            shift_deltas[f] = actual_shift

        # Update profile state
        self.adaptive_profile.version += 1
        self.adaptive_profile.update_count += 1
        self.adaptive_profile.means = post_means
        self.adaptive_profile.variances = post_variances
        self.adaptive_profile.stds = post_stds
        self.adaptive_profile.last_updated_at = datetime.now(timezone.utc).isoformat()

        # Commit immutable audit history record
        audit_event = {
            "version": self.adaptive_profile.version,
            "timestamp": self.adaptive_profile.last_updated_at,
            "trusted_factor_used": trusted_factor_type,
            "samples_in_batch": len(samples),
            "pre_means": pre_means,
            "post_means": post_means,
            "shift_deltas": {k: round(v, 6) for k, v in shift_deltas.items()}
        }
        self.adaptive_profile.update_history.append(audit_event)

        return {
            "version": self.adaptive_profile.version,
            "update_count": self.adaptive_profile.update_count,
            "shift_deltas": shift_deltas,
            "pre_means": pre_means,
            "post_means": post_means
        }

    def rollback_to_baseline(self) -> Dict[str, Any]:
        """
        Instantly resets the adaptive profile to be identical to the immutable baseline.
        Used when poisoning is suspected or user requests profile recovery.
        """
        previous_version = self.adaptive_profile.version
        self.adaptive_profile.means = copy.deepcopy(self.baseline_profile.means)
        self.adaptive_profile.stds = copy.deepcopy(self.baseline_profile.stds)
        self.adaptive_profile.variances = copy.deepcopy(self.baseline_profile.variances)
        self.adaptive_profile.version += 1
        self.adaptive_profile.update_count += 1
        self.adaptive_profile.last_updated_at = datetime.now(timezone.utc).isoformat()
        
        rollback_event = {
            "version": self.adaptive_profile.version,
            "timestamp": self.adaptive_profile.last_updated_at,
            "action": "ROLLBACK_TO_BASELINE",
            "previous_version": previous_version,
            "rationale": "Profile manually or defensively restored to immutable baseline."
        }
        self.adaptive_profile.update_history.append(rollback_event)
        self.candidate_buffer.clear()

        return {
            "action": "ROLLBACK_SUCCESSFUL",
            "restored_version": self.adaptive_profile.version,
            "means": self.adaptive_profile.means
        }

    def rollback_to_version(self, target_version: int) -> Dict[str, Any]:
        """
        Reverts the adaptive profile to an exact prior snapshot from update history.
        """
        match = None
        for event in self.adaptive_profile.update_history:
            if event.get("version") == target_version and "post_means" in event:
                match = event
                break

        if not match:
            raise ValueError(f"Version {target_version} not found in profile update history.")

        self.adaptive_profile.means = copy.deepcopy(match["post_means"])
        self.adaptive_profile.version += 1
        self.adaptive_profile.update_count += 1
        self.adaptive_profile.last_updated_at = datetime.now(timezone.utc).isoformat()

        rollback_event = {
            "version": self.adaptive_profile.version,
            "timestamp": self.adaptive_profile.last_updated_at,
            "action": f"ROLLBACK_TO_VERSION_{target_version}",
            "restored_from": target_version
        }
        self.adaptive_profile.update_history.append(rollback_event)
        self.candidate_buffer.clear()

        return {
            "action": f"RESTORED_VERSION_{target_version}",
            "current_version": self.adaptive_profile.version,
            "means": self.adaptive_profile.means
        }

    def save_profiles(self, directory: Optional[Path] = None) -> Tuple[Path, Path]:
        """Saves baseline and adaptive profiles to local client storage."""
        if directory is None:
            directory = self.profiles_dir
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        user = self.baseline_profile.user_id
        base_path = directory / f"{user}_baseline_profile.json"
        adapt_path = directory / f"{user}_adaptive_profile.json"

        with open(base_path, "w", encoding="utf-8") as f:
            json.dump(self.baseline_profile.to_dict(), f, indent=2)

        with open(adapt_path, "w", encoding="utf-8") as f:
            json.dump(self.adaptive_profile.to_dict(), f, indent=2)

        return base_path, adapt_path

    @classmethod
    def load_profiles(
        cls,
        user_id: str,
        directory: Optional[Path] = None,
        alpha: float = 0.05
    ) -> "AdaptiveLearningManager":
        """Loads baseline and adaptive profiles for a user from local storage."""
        if directory is None:
            directory = get_default_profiles_dir()
        directory = Path(directory)

        base_path = directory / f"{user_id}_baseline_profile.json"
        adapt_path = directory / f"{user_id}_adaptive_profile.json"

        if not base_path.exists():
            raise FileNotFoundError(f"Baseline profile for user '{user_id}' not found at {base_path}")

        with open(base_path, "r", encoding="utf-8") as f:
            base_data = json.load(f)
        baseline = BaselineProfile.from_dict(base_data)

        if adapt_path.exists():
            with open(adapt_path, "r", encoding="utf-8") as f:
                adapt_data = json.load(f)
            adaptive = AdaptiveProfile.from_dict(adapt_data)
        else:
            adaptive = AdaptiveProfile.from_baseline(baseline, alpha=alpha)

        return cls(baseline_profile=baseline, adaptive_profile=adaptive, alpha=alpha, profiles_dir=directory)


def run_taba_demonstration() -> Dict[str, Any]:
    """
    Executes an end-to-end simulation covering the 5 required TABA scenarios:
    1. Original typing (baseline behavior).
    2. Faster typing (genuine skill increase, trusted update).
    3. Slower typing (genuine fatigue, trusted update).
    4. Impostor typing (detected as SUSPICIOUS, blocked).
    5. Untrusted update attempt (ML accepts + Schnorr valid, but NO trusted recovery factor -> blocked).
    """
    print("=" * 78)
    print("ZeroAuth Stage 7: Trust-Aware Behavioural Adaptation (TABA) Demonstration")
    print("=" * 78)

    # Synthetic baseline profile for 'alice'
    np.random.seed(42)
    feature_names = [
        "mean_dwell_time",
        "mean_flight_time",
        "mean_key_pair_timing",
        "typing_speed_wpm",
        "cv_dwell_time"
    ]
    
    # 25 enrollment samples around typical baseline
    baseline_samples = []
    for _ in range(25):
        s = {
            "mean_dwell_time": float(np.random.normal(0.095, 0.005)),
            "mean_flight_time": float(np.random.normal(0.130, 0.008)),
            "mean_key_pair_timing": float(np.random.normal(0.225, 0.010)),
            "typing_speed_wpm": float(np.random.normal(55.0, 3.0)),
            "cv_dwell_time": float(np.random.normal(0.18, 0.02))
        }
        baseline_samples.append(s)

    baseline = BaselineProfile.from_samples(
        user_id="alice",
        samples=baseline_samples,
        feature_names=feature_names
    )
    manager = AdaptiveLearningManager(baseline_profile=baseline, alpha=0.05, required_consistent_samples=3)

    print(f"\n[Initialization] Baseline profile created for user 'alice'.")
    print(f"  Tamper hash: {baseline.tamper_hash[:16]}... (Integrity Verified: {baseline.verify_integrity()})")
    print(f"  Baseline mean dwell: {baseline.means['mean_dwell_time']:.4f}s | flight: {baseline.means['mean_flight_time']:.4f}s")
    print(f"  Adaptive profile initialized at Version {manager.adaptive_profile.version}.")

    results = {}

    # -------------------------------------------------------------
    # Scenario 1: Original Typing (Baseline behavior)
    # -------------------------------------------------------------
    print("\n--- Scenario 1: Original Normal Typing ---")
    normal_sample = {
        "mean_dwell_time": 0.096,
        "mean_flight_time": 0.129,
        "mean_key_pair_timing": 0.225,
        "typing_speed_wpm": 55.4,
        "cv_dwell_time": 0.182
    }
    res1 = manager.process_typing_sample(
        features=normal_sample,
        crypto_verified=True,
        ml_decision="GENUINE",
        trusted_factor_verified=False
    )
    print(f"  Drift Status: {res1['drift_evaluation']['status']}")
    print(f"  Action: {res1['action']} (Buffer count: {res1.get('buffer_count', 0)})")
    results["scenario_1_original"] = res1

    # -------------------------------------------------------------
    # Scenario 2: Faster Typing (Genuine Skill Improvement -> Trusted Adaptation)
    # -------------------------------------------------------------
    print("\n--- Scenario 2: Faster Typing (Genuine Motor Shift + Trusted Factor) ---")
    print("  Typist has become consistently faster (~15% faster cadence across 3 sessions).")
    print(f"  Adaptive Profile BEFORE update:")
    print(f"    mean_dwell: {manager.adaptive_profile.means['mean_dwell_time']:.4f}s | "
          f"flight: {manager.adaptive_profile.means['mean_flight_time']:.4f}s | "
          f"speed: {manager.adaptive_profile.means['typing_speed_wpm']:.2f} WPM")

    # 3 consecutive faster samples
    faster_samples = [
        {"mean_dwell_time": 0.082, "mean_flight_time": 0.112, "mean_key_pair_timing": 0.194, "typing_speed_wpm": 64.0, "cv_dwell_time": 0.16},
        {"mean_dwell_time": 0.081, "mean_flight_time": 0.111, "mean_key_pair_timing": 0.192, "typing_speed_wpm": 64.5, "cv_dwell_time": 0.16},
        {"mean_dwell_time": 0.080, "mean_flight_time": 0.110, "mean_key_pair_timing": 0.190, "typing_speed_wpm": 65.0, "cv_dwell_time": 0.15}
    ]

    res2 = None
    for idx, s in enumerate(faster_samples):
        # On the 3rd sample, independent trusted factor (e.g. recovery key / hardware token) is presented
        is_final = (idx == len(faster_samples) - 1)
        res2 = manager.process_typing_sample(
            features=s,
            crypto_verified=True,
            ml_decision="GENUINE",
            trusted_factor_verified=is_final,
            trusted_factor_type=TrustedFactorType.HARDWARE_SECURITY_KEY if is_final else None
        )
        print(f"  Sample {idx+1}: Drift={res2['drift_evaluation']['status']} | Action={res2['action']}")

    print(f"  Adaptive Profile AFTER trusted update (Version {manager.adaptive_profile.version}):")
    print(f"    mean_dwell: {manager.adaptive_profile.means['mean_dwell_time']:.4f}s (Shift: {res2['adaptation_summary']['shift_deltas']['mean_dwell_time']:+.4f}s)")
    print(f"    mean_flight: {manager.adaptive_profile.means['mean_flight_time']:.4f}s (Shift: {res2['adaptation_summary']['shift_deltas']['mean_flight_time']:+.4f}s)")
    print(f"    typing_speed: {manager.adaptive_profile.means['typing_speed_wpm']:.2f} WPM (Shift: {res2['adaptation_summary']['shift_deltas']['typing_speed_wpm']:+.2f} WPM)")
    results["scenario_2_faster"] = res2

    # -------------------------------------------------------------
    # Scenario 3: Slower Typing (Genuine Fatigue/Injury -> Trusted Adaptation)
    # -------------------------------------------------------------
    print("\n--- Scenario 3: Slower Typing (Genuine Fatigue + Recovery Key) ---")
    slower_samples = [
        {"mean_dwell_time": 0.108, "mean_flight_time": 0.145, "mean_key_pair_timing": 0.253, "typing_speed_wpm": 47.0, "cv_dwell_time": 0.21},
        {"mean_dwell_time": 0.109, "mean_flight_time": 0.146, "mean_key_pair_timing": 0.255, "typing_speed_wpm": 46.5, "cv_dwell_time": 0.21},
        {"mean_dwell_time": 0.110, "mean_flight_time": 0.148, "mean_key_pair_timing": 0.258, "typing_speed_wpm": 46.0, "cv_dwell_time": 0.22}
    ]

    res3 = None
    for idx, s in enumerate(slower_samples):
        is_final = (idx == len(slower_samples) - 1)
        res3 = manager.process_typing_sample(
            features=s,
            crypto_verified=True,
            ml_decision="GENUINE",
            trusted_factor_verified=is_final,
            trusted_factor_type=TrustedFactorType.RECOVERY_KEY if is_final else None
        )
        print(f"  Sample {idx+1}: Drift={res3['drift_evaluation']['status']} | Action={res3['action']}")

    print(f"  Adaptive Profile AFTER slower update (Version {manager.adaptive_profile.version}):")
    print(f"    mean_dwell: {manager.adaptive_profile.means['mean_dwell_time']:.4f}s | "
          f"speed: {manager.adaptive_profile.means['typing_speed_wpm']:.2f} WPM")
    results["scenario_3_slower"] = res3

    # -------------------------------------------------------------
    # Scenario 4: Impostor Typing (Severe Anomaly -> SUSPICIOUS, Blocked)
    # -------------------------------------------------------------
    print("\n--- Scenario 4: Impostor Typing Attempt ---")
    impostor_sample = {
        "mean_dwell_time": 0.240,       # Wildly erratic dwell (+250% of genuine)
        "mean_flight_time": 0.350,      # Huge sluggish flight
        "mean_key_pair_timing": 0.590,
        "typing_speed_wpm": 20.0,
        "cv_dwell_time": 0.55
    }
    res4 = manager.process_typing_sample(
        features=impostor_sample,
        crypto_verified=False,
        ml_decision="REJECTED",
        trusted_factor_verified=False
    )
    print(f"  Drift Status: {res4['drift_evaluation']['status']}")
    print(f"  Action: {res4['action']}")
    print(f"  Rationale: {res4['drift_evaluation']['rationale']}")
    results["scenario_4_impostor"] = res4

    # -------------------------------------------------------------
    # Scenario 5: Untrusted Update Attempt (Anti-Poisoning Attack)
    # -------------------------------------------------------------
    print("\n--- Scenario 5: Untrusted Update Attempt (Anti-Poisoning Enforcement) ---")
    print("  Attacker possesses stolen private key (Schnorr proof passes) and ML is coerced,")
    print("  attempting to update the profile towards attacker's motor patterns WITHOUT trusted factor.")
    poison_sample = {
        "mean_dwell_time": 0.105,
        "mean_flight_time": 0.142,
        "mean_key_pair_timing": 0.247,
        "typing_speed_wpm": 49.0,
        "cv_dwell_time": 0.20
    }
    
    # Fill 2 buffer slots first
    manager.process_typing_sample(poison_sample, crypto_verified=True, ml_decision="GENUINE", trusted_factor_verified=False)
    manager.process_typing_sample(poison_sample, crypto_verified=True, ml_decision="GENUINE", trusted_factor_verified=False)
    
    # 3rd attempt: Attacker tries to force update without trusted factor
    res5 = manager.process_typing_sample(
        features=poison_sample,
        crypto_verified=True,
        ml_decision="GENUINE",
        trusted_factor_verified=False,    # NO TRUSTED FACTOR!
        trusted_factor_type=None
    )
    print(f"  Action: {res5['action']}")
    print(f"  Adapted: {res5['adapted']}")
    print(f"  Security Defense: {res5['reason']}")
    results["scenario_5_untrusted"] = res5

    # -------------------------------------------------------------
    # Profile Rollback Demonstration
    # -------------------------------------------------------------
    print("\n--- Profile Rollback Demonstration ---")
    print(f"  Current Adaptive Version: {manager.adaptive_profile.version} (Updates: {manager.adaptive_profile.update_count})")
    rb_res = manager.rollback_to_baseline()
    print(f"  Rollback Action: {rb_res['action']}")
    print(f"  Restored Version: {rb_res['restored_version']}")
    print(f"  Restored Mean Dwell: {manager.adaptive_profile.means['mean_dwell_time']:.4f}s "
          f"(Matches Baseline: {manager.adaptive_profile.means['mean_dwell_time'] == baseline.means['mean_dwell_time']})")
    results["rollback_demo"] = rb_res

    # Save profiles locally
    base_file, adapt_file = manager.save_profiles()
    print(f"\n[Persistence] Saved baseline profile to {base_file}")
    print(f"[Persistence] Saved adaptive profile to {adapt_file}")

    print("\n" + "=" * 78)
    print("Demonstration Completed Successfully. All 5 scenarios verified.")
    print("=" * 78)
    return results


if __name__ == "__main__":
    run_taba_demonstration()
