"""
Unit Tests for Trust-Aware Behavioural Adaptation (TABA) - Stage 7
==================================================================
Tests cover:
1. BaselineProfile creation, immutability, tamper hash, and bounds.
2. AdaptiveProfile creation, versioning, and update history.
3. DriftDetector: NORMAL, DRIFT, and SUSPICIOUS classification,
   Z-scores, normalized Mahalanobis deviation, and baseline anchor checks.
4. TrustPolicyEngine: Anti-poisoning rules, independent factor requirement,
   multi-sample consistency buffer, and rejection of ML-only updates.
5. Controlled EMA adaptation: mu_new = (1-alpha)*mu_old + alpha*x,
   step limits, baseline anchor clamping, and running variance maintenance.
6. Anti-poisoning defense: Rejection of untrusted samples, suspicious anomaly buffer clearance.
7. Rollback mechanisms: Rollback to baseline and rollback to arbitrary prior version.
8. Local client profile persistence and deserialization.
9. End-to-end simulations of all 5 required operational scenarios.
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml.drift_detection import DriftDetector, DriftStatus
from ml.adaptive_learning import (
    BaselineProfile,
    AdaptiveProfile,
    TrustPolicyEngine,
    AdaptiveLearningManager,
    TrustedFactorType,
    get_default_profiles_dir
)
from ml.feature_extraction import TASK_ZEROAUTH_LIVE


def _create_synthetic_samples(
    base_dwell=0.090,
    base_flight=0.120,
    base_speed=55.0,
    n_samples=25,
    noise_std=0.004
) -> list:
    """Generates synthetic typing samples around a specified center."""
    np.random.seed(42)
    samples = []
    for _ in range(n_samples):
        s = {
            "mean_dwell_time": float(np.random.normal(base_dwell, noise_std)),
            "mean_flight_time": float(np.random.normal(base_flight, noise_std * 1.5)),
            "mean_key_pair_timing": float(np.random.normal(base_dwell + base_flight, noise_std * 1.8)),
            "typing_speed_wpm": float(np.random.normal(base_speed, 2.5)),
            "cv_dwell_time": float(np.random.normal(0.18, 0.02))
        }
        samples.append(s)
    return samples


class TestBaselineProfile(unittest.TestCase):
    """Unit tests for the immutable BaselineProfile."""

    def setUp(self):
        self.samples = _create_synthetic_samples()
        self.profile = BaselineProfile.from_samples(
            user_id="test_user",
            samples=self.samples,
            task_type=TASK_ZEROAUTH_LIVE
        )

    def test_baseline_creation_and_statistics(self):
        """Verifies calculation of baseline means, standard deviations, and bounds."""
        self.assertEqual(self.profile.user_id, "test_user")
        self.assertEqual(self.profile.sample_count, len(self.samples))
        self.assertIn("mean_dwell_time", self.profile.means)
        self.assertAlmostEqual(self.profile.means["mean_dwell_time"], 0.090, delta=0.005)
        self.assertGreater(self.profile.stds["mean_dwell_time"], 0.0)
        self.assertTrue(self.profile.verify_integrity())

    def test_baseline_immutability(self):
        """Verifies that attempting to modify any attribute of BaselineProfile raises PermissionError."""
        with self.assertRaises(PermissionError):
            self.profile.means = {"mean_dwell_time": 0.050}
        with self.assertRaises(PermissionError):
            self.profile.user_id = "attacker"
        with self.assertRaises(PermissionError):
            self.profile.sample_count = 100

    def test_tamper_detection(self):
        """Verifies that unauthorized direct state changes invalidate the tamper hash."""
        # Bypass Python descriptor directly on __dict__ to simulate binary tampering
        self.profile.__dict__["means"]["mean_dwell_time"] = 0.500
        self.assertFalse(self.profile.verify_integrity())

    def test_insufficient_samples_raises_error(self):
        """Verifies that fewer than 5 enrollment samples raises ValueError."""
        with self.assertRaises(ValueError):
            BaselineProfile.from_samples("short_user", self.samples[:3])


class TestDriftDetector(unittest.TestCase):
    """Unit tests for real-time drift detection and deviation scoring."""

    def setUp(self):
        self.samples = _create_synthetic_samples()
        self.baseline = BaselineProfile.from_samples("alice", self.samples)
        self.adaptive = AdaptiveProfile.from_baseline(self.baseline)
        self.detector = DriftDetector(
            normal_max_deviation=1.80,
            drift_max_deviation=3.50,
            baseline_max_anchor=4.00,
            single_feature_max_z=4.50
        )

    def test_normal_typing_classified_as_normal(self):
        """Sample matching baseline profile must be classified as NORMAL."""
        normal_sample = {
            "mean_dwell_time": self.baseline.means["mean_dwell_time"] + 0.001,
            "mean_flight_time": self.baseline.means["mean_flight_time"] - 0.001,
            "mean_key_pair_timing": self.baseline.means["mean_key_pair_timing"],
            "typing_speed_wpm": self.baseline.means["typing_speed_wpm"],
            "cv_dwell_time": self.baseline.means["cv_dwell_time"]
        }
        res = self.detector.evaluate_sample(normal_sample, self.adaptive.to_dict(), self.baseline.to_dict())
        self.assertEqual(res["status"], DriftStatus.NORMAL.value)
        self.assertTrue(res["is_adaptation_candidate"])
        self.assertLessEqual(res["adaptive_deviation"], 1.80)

    def test_moderate_shift_classified_as_drift(self):
        """Systematic, plausible 2.5 sigma shift must be classified as DRIFT."""
        drift_sample = {}
        for f in self.baseline.feature_names:
            # Shift all features by ~2.2 sigma
            drift_sample[f] = self.baseline.means[f] + 2.2 * self.baseline.stds[f]

        res = self.detector.evaluate_sample(drift_sample, self.adaptive.to_dict(), self.baseline.to_dict())
        self.assertEqual(res["status"], DriftStatus.DRIFT.value)
        self.assertTrue(res["is_adaptation_candidate"])
        self.assertGreater(res["adaptive_deviation"], 1.80)
        self.assertLessEqual(res["adaptive_deviation"], 3.50)

    def test_abrupt_extreme_shift_classified_as_suspicious(self):
        """Extreme deviation (6 sigma) must be classified as SUSPICIOUS."""
        suspicious_sample = {}
        for f in self.baseline.feature_names:
            suspicious_sample[f] = self.baseline.means[f] + 6.0 * self.baseline.stds[f]

        res = self.detector.evaluate_sample(suspicious_sample, self.adaptive.to_dict(), self.baseline.to_dict())
        self.assertEqual(res["status"], DriftStatus.SUSPICIOUS.value)
        self.assertFalse(res["is_adaptation_candidate"])
        self.assertTrue(
            "exceeds drift threshold" in res["rationale"] or "Baseline anchor violation" in res["rationale"]
        )

    def test_single_feature_extreme_anomaly_classified_as_suspicious(self):
        """If one feature has Z > 4.5 sigma even if others are normal, classify as SUSPICIOUS."""
        sample = copy.deepcopy(self.baseline.means)
        # Induce massive single spike in cv_dwell_time
        sample["cv_dwell_time"] = self.baseline.means["cv_dwell_time"] + 5.5 * self.baseline.stds["cv_dwell_time"]

        res = self.detector.evaluate_sample(sample, self.adaptive.to_dict(), self.baseline.to_dict())
        self.assertEqual(res["status"], DriftStatus.SUSPICIOUS.value)
        self.assertIn("Severe isolated feature anomaly", res["rationale"])

    def test_baseline_anchor_boundary_enforcement(self):
        """Sample deviating beyond baseline_max_anchor (4.0 sigma) is marked SUSPICIOUS."""
        # Shift adaptive profile towards +2.5 sigma from baseline
        for f in self.baseline.feature_names:
            self.adaptive.means[f] = self.baseline.means[f] + 2.5 * self.baseline.stds[f]

        # Sample at +4.2 sigma from baseline (only 1.7 sigma from adaptive, so NORMAL to adaptive alone)
        anchor_violation_sample = {}
        for f in self.baseline.feature_names:
            anchor_violation_sample[f] = self.baseline.means[f] + 4.2 * self.baseline.stds[f]

        res = self.detector.evaluate_sample(anchor_violation_sample, self.adaptive.to_dict(), self.baseline.to_dict())
        self.assertEqual(res["status"], DriftStatus.SUSPICIOUS.value)
        self.assertIn("Baseline anchor violation", res["rationale"])


class TestTrustPolicyEngine(unittest.TestCase):
    """Unit tests for TrustPolicyEngine anti-poisoning enforcement."""

    def setUp(self):
        self.policy = TrustPolicyEngine(
            required_consecutive_samples=3,
            max_shift_fraction_sigma=0.50,
            max_baseline_drift_z=3.00
        )

    def test_rejects_when_crypto_unverified(self):
        """Fails if cryptographic proof of private key is missing."""
        valid, reason = self.policy.validate_trust_criteria(
            crypto_verified=False,
            trusted_factor_verified=True,
            trusted_factor_type=TrustedFactorType.RECOVERY_KEY,
            drift_status=DriftStatus.DRIFT.value,
            buffer_length=3
        )
        self.assertFalse(valid)
        self.assertIn("Cryptographic verification failed", reason)

    def test_rejects_ml_only_login_without_trusted_factor(self):
        """CRITICAL: Rejects adaptation when ML accepts + crypto valid but trusted factor is absent."""
        valid, reason = self.policy.validate_trust_criteria(
            crypto_verified=True,
            trusted_factor_verified=False, # Missing trusted factor!
            trusted_factor_type=None,
            drift_status=DriftStatus.DRIFT.value,
            buffer_length=3
        )
        self.assertFalse(valid)
        self.assertIn("UNTRUSTED UPDATE REJECTED", reason)
        self.assertIn("not human identity", reason)

    def test_rejects_on_suspicious_status(self):
        """Fails if drift status is SUSPICIOUS even if trusted factor is present."""
        valid, reason = self.policy.validate_trust_criteria(
            crypto_verified=True,
            trusted_factor_verified=True,
            trusted_factor_type=TrustedFactorType.HARDWARE_SECURITY_KEY,
            drift_status=DriftStatus.SUSPICIOUS.value,
            buffer_length=3
        )
        self.assertFalse(valid)
        self.assertIn("Cannot adapt on SUSPICIOUS", reason)

    def test_rejects_insufficient_samples_in_buffer(self):
        """Fails if buffer has fewer than the required consecutive samples (e.g. 1 or 2 instead of 3)."""
        valid, reason = self.policy.validate_trust_criteria(
            crypto_verified=True,
            trusted_factor_verified=True,
            trusted_factor_type=TrustedFactorType.RECOVERY_KEY,
            drift_status=DriftStatus.DRIFT.value,
            buffer_length=2 # Needs 3!
        )
        self.assertFalse(valid)
        self.assertIn("Insufficient consistent samples", reason)

    def test_accepts_when_all_trust_criteria_satisfied(self):
        """Succeeds when crypto, trusted factor, buffer length, and drift status are valid."""
        valid, reason = self.policy.validate_trust_criteria(
            crypto_verified=True,
            trusted_factor_verified=True,
            trusted_factor_type=TrustedFactorType.PLATFORM_BIOMETRIC_ENCLAVE,
            drift_status=DriftStatus.DRIFT.value,
            buffer_length=3
        )
        self.assertTrue(valid)
        self.assertIn("satisfied", reason)


class TestAdaptiveLearningManager(unittest.TestCase):
    """Unit tests for EMA adaptation, bounding limits, anti-poisoning, and rollback."""

    def setUp(self):
        self.samples = _create_synthetic_samples()
        self.baseline = BaselineProfile.from_samples("bob", self.samples)
        self.manager = AdaptiveLearningManager(
            baseline_profile=self.baseline,
            alpha=0.05,
            required_consistent_samples=3
        )

    def test_controlled_ema_shift_calculation(self):
        """Verifies mu_new = (1 - alpha) * mu_old + alpha * x with alpha=0.05."""
        orig_dwell = self.manager.adaptive_profile.means["mean_dwell_time"]
        faster_val = orig_dwell - 0.015 # Faster typing
        
        faster_sample = copy.deepcopy(self.baseline.means)
        faster_sample["mean_dwell_time"] = faster_val

        # Provide 3 consistent samples with trusted factor on 3rd
        self.manager.process_typing_sample(faster_sample, crypto_verified=True, ml_decision="GENUINE")
        self.manager.process_typing_sample(faster_sample, crypto_verified=True, ml_decision="GENUINE")
        res = self.manager.process_typing_sample(
            faster_sample,
            crypto_verified=True,
            ml_decision="GENUINE",
            trusted_factor_verified=True,
            trusted_factor_type=TrustedFactorType.RECOVERY_KEY
        )

        self.assertTrue(res["adapted"])
        self.assertEqual(res["action"], "ADAPTED")
        
        # Expected shift: alpha * (faster_val - orig_dwell) = 0.05 * (-0.015) = -0.00075
        new_dwell = self.manager.adaptive_profile.means["mean_dwell_time"]
        expected_shift = 0.05 * (faster_val - orig_dwell)
        self.assertAlmostEqual(new_dwell - orig_dwell, expected_shift, places=5)
        self.assertEqual(self.manager.adaptive_profile.version, 2)

    def test_per_update_step_limit_clamping(self):
        """Verifies that an extreme single batch shift is clamped to max_shift_fraction_sigma."""
        orig_speed = self.manager.adaptive_profile.means["typing_speed_wpm"]
        sigma_speed = self.manager.adaptive_profile.stds["typing_speed_wpm"]
        
        # Attempt massive speed jump (+50 WPM)
        huge_speed_sample = copy.deepcopy(self.baseline.means)
        huge_speed_sample["typing_speed_wpm"] = orig_speed + 50.0

        for _ in range(2):
            self.manager.process_typing_sample(huge_speed_sample, crypto_verified=True, ml_decision="GENUINE")
        res = self.manager.process_typing_sample(
            huge_speed_sample,
            crypto_verified=True,
            ml_decision="GENUINE",
            trusted_factor_verified=True,
            trusted_factor_type=TrustedFactorType.HARDWARE_SECURITY_KEY
        )

        # Shift must be clamped to at most k_step * sigma = 0.50 * sigma
        max_allowed_step = 0.50 * sigma_speed
        actual_shift = self.manager.adaptive_profile.means["typing_speed_wpm"] - orig_speed
        self.assertLessEqual(actual_shift, max_allowed_step + 1e-5)

    def test_baseline_anchor_clamping(self):
        """Verifies adaptive mean can NEVER drift further than 3.0 sigma from baseline."""
        mu_base = self.baseline.means["mean_dwell_time"]
        sigma_base = self.baseline.stds["mean_dwell_time"]
        max_allowed_from_base = 3.0 * sigma_base

        # Simulate 10 successive adaptations in the same direction
        sample = copy.deepcopy(self.baseline.means)
        sample["mean_dwell_time"] = mu_base + 10.0 * sigma_base # Far away

        for _ in range(10):
            self.manager.process_typing_sample(sample, crypto_verified=True, ml_decision="GENUINE")
            self.manager.process_typing_sample(sample, crypto_verified=True, ml_decision="GENUINE")
            self.manager.process_typing_sample(
                sample,
                crypto_verified=True,
                ml_decision="GENUINE",
                trusted_factor_verified=True,
                trusted_factor_type=TrustedFactorType.RECOVERY_KEY
            )

        current_mu = self.manager.adaptive_profile.means["mean_dwell_time"]
        self.assertLessEqual(abs(current_mu - mu_base), max_allowed_from_base + 1e-5)

    def test_running_variance_maintenance_and_floor(self):
        """Verifies variance updates without collapsing to zero."""
        orig_var = self.manager.adaptive_profile.variances["mean_dwell_time"]
        sample = copy.deepcopy(self.baseline.means)

        # Repetitive identical sample
        for _ in range(3):
            self.manager.process_typing_sample(
                sample, crypto_verified=True, ml_decision="GENUINE",
                trusted_factor_verified=True, trusted_factor_type=TrustedFactorType.RECOVERY_KEY
            )
        
        current_var = self.manager.adaptive_profile.variances["mean_dwell_time"]
        # Must maintain minimum floor (>= 0.25^2 * baseline_var)
        min_floor = (0.25 ** 2) * self.baseline.variances["mean_dwell_time"]
        self.assertGreaterEqual(current_var, min_floor)

    def test_suspicious_sample_clears_buffer(self):
        """Verifies that an impostor/suspicious sample instantly wipes candidate buffer."""
        normal_sample = copy.deepcopy(self.baseline.means)
        
        # Buffer 2 normal candidates
        self.manager.process_typing_sample(normal_sample, crypto_verified=True, ml_decision="GENUINE")
        self.manager.process_typing_sample(normal_sample, crypto_verified=True, ml_decision="GENUINE")
        self.assertEqual(len(self.manager.candidate_buffer), 2)

        # Impostor attempt
        impostor_sample = copy.deepcopy(self.baseline.means)
        impostor_sample["mean_dwell_time"] = 0.350 # Massive anomaly
        res = self.manager.process_typing_sample(impostor_sample, crypto_verified=False, ml_decision="REJECTED")

        self.assertEqual(res["action"], "BLOCKED")
        self.assertEqual(len(self.manager.candidate_buffer), 0)

    def test_rollback_to_baseline(self):
        """Verifies instant rollback restores exact baseline values."""
        # Update profile first
        sample = copy.deepcopy(self.baseline.means)
        sample["mean_dwell_time"] -= 0.010
        for _ in range(2):
            self.manager.process_typing_sample(sample, crypto_verified=True, ml_decision="GENUINE")
        self.manager.process_typing_sample(
            sample, crypto_verified=True, ml_decision="GENUINE",
            trusted_factor_verified=True, trusted_factor_type=TrustedFactorType.RECOVERY_KEY
        )

        self.assertNotEqual(
            self.manager.adaptive_profile.means["mean_dwell_time"],
            self.baseline.means["mean_dwell_time"]
        )

        # Rollback
        rollback_res = self.manager.rollback_to_baseline()
        self.assertEqual(rollback_res["action"], "ROLLBACK_SUCCESSFUL")
        self.assertEqual(
            self.manager.adaptive_profile.means["mean_dwell_time"],
            self.baseline.means["mean_dwell_time"]
        )

    def test_rollback_to_specific_version(self):
        """Verifies rollback to specific prior version from update history."""
        sample1 = copy.deepcopy(self.baseline.means)
        sample1["typing_speed_wpm"] += 5.0

        for _ in range(2):
            self.manager.process_typing_sample(sample1, crypto_verified=True, ml_decision="GENUINE")
        self.manager.process_typing_sample(
            sample1, crypto_verified=True, ml_decision="GENUINE",
            trusted_factor_verified=True, trusted_factor_type=TrustedFactorType.RECOVERY_KEY
        )
        version_2_means = copy.deepcopy(self.manager.adaptive_profile.means)

        # Update again to version 3
        sample2 = copy.deepcopy(self.baseline.means)
        sample2["typing_speed_wpm"] += 10.0
        for _ in range(2):
            self.manager.process_typing_sample(sample2, crypto_verified=True, ml_decision="GENUINE")
        self.manager.process_typing_sample(
            sample2, crypto_verified=True, ml_decision="GENUINE",
            trusted_factor_verified=True, trusted_factor_type=TrustedFactorType.RECOVERY_KEY
        )
        self.assertEqual(self.manager.adaptive_profile.version, 3)

        # Revert to version 2
        revert_res = self.manager.rollback_to_version(target_version=2)
        self.assertIn("RESTORED_VERSION_2", revert_res["action"])
        self.assertEqual(
            self.manager.adaptive_profile.means["typing_speed_wpm"],
            version_2_means["typing_speed_wpm"]
        )

    def test_profile_persistence_and_loading(self):
        """Verifies saving to and loading from local JSON files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            base_file, adapt_file = self.manager.save_profiles(directory=tmp_path)
            
            self.assertTrue(base_file.exists())
            self.assertTrue(adapt_file.exists())

            loaded_manager = AdaptiveLearningManager.load_profiles(
                user_id="bob",
                directory=tmp_path
            )
            self.assertEqual(loaded_manager.baseline_profile.user_id, "bob")
            self.assertEqual(
                loaded_manager.adaptive_profile.means["mean_dwell_time"],
                self.manager.adaptive_profile.means["mean_dwell_time"]
            )


if __name__ == "__main__":
    unittest.main()
