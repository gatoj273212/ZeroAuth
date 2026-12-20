"""
ZeroAuth Local Agent: Local Authentication & Cryptographic Bridge (Stage 10)
============================================================================
Coordinates local client-side biometric verification, machine learning inference,
trust-aware behavioural adaptation (TABA), and authorization-gated Schnorr proof generation.

Core Security & Architectural Invariants:
1. Local Boundary:
   - All machine learning inference (Random Forest + One-Class SVM) is executed LOCALLY.
   - The browser never performs classification, and the backend never receives timing features.
2. Anti-Bypass Authorization Gating:
   - Schnorr ZKP proof generation is PHYSICALLY BLOCKED unless the local ML engine
     has verified the keystroke dynamics and issued a short-lived, single-use auth ticket.
   - The private key x cannot be accessed or used without a valid, unconsumed auth ticket.
3. Zero Plaintext Key Leaks:
   - Private key x is stored securely via OS-level protection (Windows DPAPI) and never exposed.
4. Trust-Aware Adaptation:
   - Profile adaptation is never triggered by casual ML acceptance alone; requires
     cryptographic proof and independent trusted factor verification.
"""

import copy
import hashlib
import json
import math
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import joblib

# Ensure project root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_BASE_DIR = _CURRENT_DIR.parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

from local_agent.key_storage import SecureKeyStore, get_default_store
from zeroauth_crypto.key_generation import SchnorrGroup, get_default_group, generate_keypair
from zeroauth_crypto.schnorr import SchnorrProver, SchnorrProof
from zeroauth_crypto.verification import SchnorrVerifier
from ml.feature_extraction import CORE_BEHAVIOURAL_FEATURES, TASK_ZEROAUTH_LIVE
from ml.train_random_forest import train_live_phrase_rf
from ml.train_one_class_svm import train_live_phrase_ocsvm
from ml.hybrid_decision import HybridAuthenticationEngine, HybridAuthenticationDecision
from ml.adaptive_learning import (
    BaselineProfile,
    AdaptiveProfile,
    AdaptiveLearningManager,
    TrustPolicyEngine,
    TrustedFactorType
)
from ml.drift_detection import DriftDetector, DriftStatus


def get_default_local_models_dir() -> Path:
    """Returns local user model storage directory."""
    p = _BASE_DIR / "local_agent" / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_default_local_profiles_dir() -> Path:
    """Returns local behavioural profiles directory."""
    p = _BASE_DIR / "local_agent" / "profiles"
    p.mkdir(parents=True, exist_ok=True)
    return p


class LocalAuthPipeline:
    """
    Main orchestration engine for local user enrollment, behavioural verification,
    and gated cryptographic Schnorr proof generation.
    """

    def __init__(
        self,
        models_root: Optional[Union[str, Path]] = None,
        profiles_root: Optional[Union[str, Path]] = None,
        key_store: Optional[SecureKeyStore] = None,
        group: Optional[SchnorrGroup] = None,
        ticket_ttl_seconds: float = 60.0,
        hybrid_engine: Optional[HybridAuthenticationEngine] = None
    ):
        """
        Args:
            models_root: Directory for persisting trained user ML models.
            profiles_root: Directory for persisting user baseline & adaptive profiles.
            key_store: SecureKeyStore instance for OS-protected private key handling.
            group: Cryptographic Schnorr subgroup (default RFC 5114 2048-bit MODP).
            ticket_ttl_seconds: Validity lifetime for single-use proof authorization tickets.
            hybrid_engine: Dual-model consensus decision engine.
        """
        self.models_root = Path(models_root) if models_root else get_default_local_models_dir()
        self.profiles_root = Path(profiles_root) if profiles_root else get_default_local_profiles_dir()
        self.models_root.mkdir(parents=True, exist_ok=True)
        self.profiles_root.mkdir(parents=True, exist_ok=True)

        self.key_store = key_store or get_default_store()
        self.group = group or get_default_group()
        self.ticket_ttl_seconds = float(ticket_ttl_seconds)
        self.hybrid_engine = hybrid_engine or HybridAuthenticationEngine(
            rf_genuine_threshold=0.60,
            rf_reject_threshold=0.40,
            ocsvm_margin_threshold=-0.05,
            ocsvm_boundary_epsilon=0.0001
        )

        # In-memory ticket registry: {ticket_id: {"user_id": str, "created_at": float, "expires_at": float, "consumed": bool}}
        self.active_tickets: Dict[str, Dict[str, Any]] = {}

        # User runtime cache: {user_id: {"rf_model": ..., "rf_scaler": ..., ...}}
        self._user_cache: Dict[str, Dict[str, Any]] = {}
        self._verified_until: Dict[str, float] = {}

    def _get_user_model_dir(self, user_id: str) -> Path:
        """Computes dedicated model storage directory for the user."""
        clean_user = "".join(c for c in user_id if c.isalnum() or c in ("-", "_")).strip()
        p = self.models_root / clean_user
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _get_user_profile_dir(self, user_id: str) -> Path:
        """Computes dedicated profile storage directory for the user."""
        clean_user = "".join(c for c in user_id if c.isalnum() or c in ("-", "_")).strip()
        p = self.profiles_root / clean_user
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ------------------------------------------------------------------
    # 1. Local User Enrollment
    # ------------------------------------------------------------------
    def enroll_user(
        self,
        user_id: str,
        enrollment_samples: List[Union[Dict[str, Any], np.ndarray]],
        feature_names: Optional[List[str]] = None,
        recovery_key: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Enrolls a new user on the local client machine:
        1. Validates >= 5 typing samples of "I love machine learning".
        2. Generates fresh Schnorr cryptographic keypair (x, Y).
        3. Securely stores private key x in OS-protected storage (DPAPI).
        4. Trains user-specific Random Forest and One-Class SVM models.
        5. Computes and saves immutable BaselineProfile and AdaptiveProfile.
        6. Returns public identity parameters (never leaks private key x).

        Args:
            user_id: Unique username / user identifier.
            enrollment_samples: List of feature dictionaries or arrays (minimum 5).
            feature_names: List of feature names. Defaults to CORE_BEHAVIOURAL_FEATURES.
            recovery_key: Optional recovery secret for trusted profile adaptation.

        Returns:
            Dictionary containing user_id, public_key, public_key_hex, and baseline summary.
        """
        if not user_id or not isinstance(user_id, str):
            raise ValueError("Valid user_id is required for enrollment.")
        if len(enrollment_samples) < 5:
            raise ValueError(f"Insufficient enrollment samples ({len(enrollment_samples)}). Minimum 5 required.")

        user_model_dir = self._get_user_model_dir(user_id)
        user_profile_dir = self._get_user_profile_dir(user_id)

        # Standardize feature names
        if feature_names is None:
            if isinstance(enrollment_samples[0], dict) and "features" in enrollment_samples[0]:
                feature_names = list(enrollment_samples[0]["features"].keys())
            elif isinstance(enrollment_samples[0], dict):
                feature_names = [k for k in enrollment_samples[0].keys() if k != "features"]
            else:
                feature_names = list(CORE_BEHAVIOURAL_FEATURES)

        # Extract numeric matrix X_gen
        X_gen_list = []
        for s in enrollment_samples:
            if isinstance(s, dict):
                feat_dict = s.get("features", s)
                row = [float(feat_dict.get(fn, 0.0)) for fn in feature_names]
            else:
                row = [float(val) for val in s]
            X_gen_list.append(row)

        X_gen = np.array(X_gen_list, dtype=np.float64)

        if X_gen.ndim != 2 or not X_gen.shape[1] or not np.isfinite(X_gen).all():
            raise ValueError("Enrollment requires finite numeric features.")
        if self.key_store.has_key(user_id):
            raise ValueError("Already enrolled on this device. Sign in with your existing key.")

        # 3. Train User-Specific Machine Learning Models
        rf_model, rf_scaler, rf_meta = train_live_phrase_rf(
            genuine_samples=X_gen,
            user_id=user_id,
            feature_names=feature_names,
            output_dir=user_model_dir,
            n_estimators=50
        )

        ocsvm_model, ocsvm_scaler, ocsvm_meta = train_live_phrase_ocsvm(
            genuine_samples=X_gen,
            user_id=user_id,
            feature_names=feature_names,
            output_dir=user_model_dir,
            nu=0.05
        )

        # 4. Create and persist Baseline & Adaptive Profiles
        means = {fn: float(np.mean(X_gen[:, i])) for i, fn in enumerate(feature_names)}
        stds = {fn: float(np.std(X_gen[:, i], ddof=1) if len(X_gen) > 1 else 0.01) for i, fn in enumerate(feature_names)}
        variances = {fn: float(np.var(X_gen[:, i], ddof=1) if len(X_gen) > 1 else 0.0001) for i, fn in enumerate(feature_names)}

        # Ensure std / variance floor
        for fn in feature_names:
            if stds[fn] < 1e-4:
                stds[fn] = 0.005
                variances[fn] = 0.005 ** 2

        baseline = BaselineProfile(
            user_id=user_id,
            task_type=TASK_ZEROAUTH_LIVE,
            feature_names=feature_names,
            means=means,
            stds=stds,
            variances=variances,
            sample_count=len(enrollment_samples)
        )
        adaptive = AdaptiveProfile.from_baseline(baseline, alpha=0.05)

        adaptive_mgr = AdaptiveLearningManager(
            baseline_profile=baseline,
            adaptive_profile=adaptive
        )
        adaptive_mgr.save_profiles(user_profile_dir)

        # 5. Store recovery credential hash if provided
        if recovery_key:
            salt = secrets.token_bytes(16)
            rec_hash = hashlib.pbkdf2_hmac("sha256", recovery_key.encode(), salt, 600_000).hex()
            with open(user_model_dir / "recovery_auth.json", "w", encoding="utf-8") as f:
                json.dump({"salt_hex": salt.hex(), "hash": rec_hash, "iterations": 600_000}, f, indent=2)

        # Persist the key only when model training and profile setup succeeded.
        private_x, public_Y = generate_keypair(self.group)
        self.key_store.store_key(user_id, private_x)

        # Clear cached models for fresh reload
        if user_id in self._user_cache:
            del self._user_cache[user_id]

        return {
            "status": "ENROLLED",
            "user_id": user_id,
            "public_key": public_Y,
            "public_key_hex": hex(public_Y)[2:],
            "samples_enrolled": len(enrollment_samples),
            "feature_count": len(feature_names),
            "baseline_summary": {
                "sample_count": baseline.sample_count,
                "tamper_hash": baseline.tamper_hash,
                "created_at": baseline.created_at
            }
        }

    # ------------------------------------------------------------------
    # 2. Model Loading & Cache Management
    # ------------------------------------------------------------------
    def load_user_artifacts(self, user_id: str) -> Dict[str, Any]:
        """Loads or retrieves cached models, scalers, and profiles for user."""
        if user_id in self._user_cache:
            return self._user_cache[user_id]

        user_model_dir = self._get_user_model_dir(user_id)
        user_profile_dir = self._get_user_profile_dir(user_id)

        rf_model_path = user_model_dir / "rf_live_model.joblib"
        rf_scaler_path = user_model_dir / "rf_live_scaler.joblib"
        rf_meta_path = user_model_dir / "rf_live_metadata.json"

        ocsvm_model_path = user_model_dir / "ocsvm_live_model.joblib"
        ocsvm_scaler_path = user_model_dir / "ocsvm_live_scaler.joblib"
        ocsvm_meta_path = user_model_dir / "ocsvm_live_metadata.json"

        if not rf_model_path.exists() or not ocsvm_model_path.exists():
            raise FileNotFoundError(f"User '{user_id}' has not been enrolled on this local agent.")

        rf_model = joblib.load(rf_model_path)
        rf_scaler = joblib.load(rf_scaler_path)
        with open(rf_meta_path, "r", encoding="utf-8") as f:
            rf_meta = json.load(f)

        ocsvm_model = joblib.load(ocsvm_model_path)
        ocsvm_scaler = joblib.load(ocsvm_scaler_path)
        with open(ocsvm_meta_path, "r", encoding="utf-8") as f:
            ocsvm_meta = json.load(f)

        adaptive_mgr = AdaptiveLearningManager.load_profiles(user_id, user_profile_dir)

        artifacts = {
            "rf_model": rf_model,
            "rf_scaler": rf_scaler,
            "rf_meta": rf_meta,
            "ocsvm_model": ocsvm_model,
            "ocsvm_scaler": ocsvm_scaler,
            "ocsvm_meta": ocsvm_meta,
            "adaptive_mgr": adaptive_mgr,
            "feature_names": rf_meta.get("feature_names", CORE_BEHAVIOURAL_FEATURES)
        }
        self._user_cache[user_id] = artifacts
        return artifacts

    # ------------------------------------------------------------------
    # 3. Local Behavioural Verification (Dual-Model + Drift Check)
    # ------------------------------------------------------------------
    def verify_typing(
        self,
        user_id: str,
        features: Union[Dict[str, float], List[float], np.ndarray],
        *, monitor_only: bool = False
    ) -> Dict[str, Any]:
        """
        Executes local keystroke dynamics verification:
        1. Formats feature vector into calibrated model order.
        2. Executes Random Forest inference -> Genuine probability P(Gen | x).
        3. Executes One-Class SVM inference -> Hyperplane margin distance d(x).
        4. Applies Hybrid Decision Engine -> Consensus verdict (GENUINE/SUSPICIOUS/REJECTED).
        5. Evaluates behavioural drift via TABA DriftDetector.
        6. GATING: If genuine and not suspicious, issues a single-use Schnorr auth ticket.

        Args:
            user_id: Authenticating user identifier.
            features: Input timing feature vector or dictionary.

        Returns:
            Verification report including decision, confidence score, drift status,
            and auth_ticket (if authenticated).
        """
        artifacts = self.load_user_artifacts(user_id)
        feature_names = artifacts["feature_names"]

        # Parse and sanitize feature dictionary
        if isinstance(features, dict):
            feat_dict = features.get("features", features)
            feature_vector = np.array([float(feat_dict.get(fn, 0.0)) for fn in feature_names], dtype=np.float64)
            features_clean = {fn: float(feat_dict.get(fn, 0.0)) for fn in feature_names}
        elif isinstance(features, (list, tuple, np.ndarray)):
            feature_vector = np.array(features, dtype=np.float64)
            if len(feature_vector) != len(feature_names):
                raise ValueError(f"Feature count mismatch: Expected {len(feature_names)}, got {len(feature_vector)}.")
            features_clean = {fn: float(feature_vector[i]) for i, fn in enumerate(feature_names)}
        else:
            raise TypeError("Features must be a dictionary or list/array of numerical timing features.")

        # Physiological sanity checks (prevent NaN, Inf, or absurd negative values)
        if np.any(np.isnan(feature_vector)) or np.any(np.isinf(feature_vector)):
            raise ValueError("Input features contain NaN or Inf values.")

        X_input = feature_vector.reshape(1, -1)

        # 1. Random Forest Inference
        rf_scaler = artifacts["rf_scaler"]
        rf_model = artifacts["rf_model"]
        X_rf_scaled = rf_scaler.transform(X_input)
        rf_proba_arr = rf_model.predict_proba(X_rf_scaled)[0]
        # Class 1 is Genuine
        rf_prob = float(rf_proba_arr[1]) if len(rf_proba_arr) > 1 else float(rf_proba_arr[0])

        # 2. One-Class SVM Inference
        ocsvm_scaler = artifacts["ocsvm_scaler"]
        ocsvm_model = artifacts["ocsvm_model"]
        X_ocsvm_scaled = ocsvm_scaler.transform(X_input)
        ocsvm_decision = float(ocsvm_model.decision_function(X_ocsvm_scaled)[0])
        ocsvm_pred = int(ocsvm_model.predict(X_ocsvm_scaled)[0])

        # 3. Hybrid Consensus Decision
        hybrid_eval = self.hybrid_engine.evaluate_sample(
            rf_prob=rf_prob,
            ocsvm_decision=ocsvm_decision,
            ocsvm_pred=ocsvm_pred
        )
        decision = hybrid_eval["decision"]
        confidence_score = hybrid_eval["confidence_score"]

        # 4. Behavioural Drift Detection (TABA)
        adaptive_mgr: AdaptiveLearningManager = artifacts["adaptive_mgr"]
        drift_eval = adaptive_mgr.drift_detector.evaluate_sample(
            features=features_clean,
            adaptive_profile=adaptive_mgr.adaptive_profile.to_dict(),
            baseline_profile=adaptive_mgr.baseline_profile.to_dict()
        )
        drift_status = drift_eval["status"]
        if hasattr(drift_status, "value"):
            drift_status = drift_status.value

        if monitor_only:
            from ml.continuous_auth import assess_window
            return assess_window(features_clean, adaptive_mgr.baseline_profile,
                                 rf_prob, ocsvm_pred, drift_status)

        # 5. Strict Proof Authorization Gating
        # An auth ticket is issued ONLY when hybrid engine decides GENUINE AND drift is not SUSPICIOUS
        is_authenticated = (decision == HybridAuthenticationDecision.GENUINE and drift_status != DriftStatus.SUSPICIOUS.value)
        auth_ticket = None
        now = time.time()

        if is_authenticated:
            auth_ticket = secrets.token_hex(32)
            self.active_tickets[auth_ticket] = {
                "user_id": user_id,
                "created_at": now,
                "expires_at": now + self.ticket_ttl_seconds,
                "consumed": False
            }

        return {
            "status": "success",
            "user_id": user_id,
            "decision": decision,
            "is_authenticated": is_authenticated,
            "confidence_score": confidence_score,
            "agreement": hybrid_eval["agreement"],
            "rf_prob": rf_prob,
            "ocsvm_margin": ocsvm_decision,
            "drift_status": str(drift_status),
            "drift_evaluation": {
                "status": str(drift_eval["status"]),
                "adaptive_deviation": drift_eval.get("adaptive_deviation", 0.0),
                "baseline_deviation": drift_eval.get("baseline_deviation", 0.0),
                "max_single_z_adaptive": drift_eval.get("max_single_z_adaptive", 0.0),
                "rationale": drift_eval.get("rationale", "")
            },
            "auth_authorized": is_authenticated,
            "auth_ticket": auth_ticket,
            "ticket_expires_in_seconds": self.ticket_ttl_seconds if is_authenticated else 0,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

    # ------------------------------------------------------------------
    # 4. Gated Cryptographic Proof Generation (Schnorr ZKP Bridge)
    # ------------------------------------------------------------------
    def generate_schnorr_proof(
        self,
        user_id: str,
        server_nonce: str,
        session_id: str,
        auth_ticket: str
    ) -> Dict[str, Any]:
        """
        Generates a non-interactive Schnorr Zero-Knowledge Proof.
        CRITICAL SECURITY GATING:
        - Requires a valid, unexpired, unconsumed auth_ticket issued by verify_typing.
        - Immediately marks the ticket as consumed (strict single-use policy).
        - Retrieves private key x from secure storage, generates proof, and wipes x.

        Args:
            user_id: Authenticating user identifier.
            server_nonce: Cryptographic challenge nonce issued by central backend.
            session_id: Active session identifier bound to the challenge.
            auth_ticket: Single-use authorization ticket from behavioural verification.

        Returns:
            SchnorrProof dictionary containing (commitment_R, response_s, nonce, session_id).

        Raises:
            PermissionError: If auth_ticket is missing, invalid, expired, or consumed.
            ValueError: If user or private key is missing.
        """
        if not auth_ticket or not isinstance(auth_ticket, str):
            raise PermissionError(
                "Cryptographic proof generation rejected: Missing authorization ticket. "
                "Local behavioural verification must precede proof generation."
            )

        ticket_record = self.active_tickets.get(auth_ticket)
        if not ticket_record:
            raise PermissionError("Cryptographic proof generation rejected: Invalid authorization ticket.")

        now = time.time()
        if ticket_record["consumed"]:
            raise PermissionError("Cryptographic proof generation rejected: Authorization ticket already consumed (single-use).")

        if now > ticket_record["expires_at"]:
            raise PermissionError("Cryptographic proof generation rejected: Authorization ticket has expired.")

        if ticket_record["user_id"] != user_id:
            raise PermissionError("Cryptographic proof generation rejected: Authorization ticket user identity mismatch.")

        # BURN TICKET IMMEDIATELY to prevent replay or race conditions
        ticket_record["consumed"] = True

        # Retrieve private key x from OS-protected secure storage
        private_x = self.key_store.get_key(user_id)
        if private_x is None:
            raise ValueError(f"Private key for user '{user_id}' not found in secure local keystore.")

        try:
            # Generate Schnorr Proof of Knowledge
            prover = SchnorrProver(private_key_x=private_x, group=self.group)
            proof = prover.generate_proof(
                user_id=user_id,
                session_id=session_id,
                server_nonce=server_nonce
            )
            # A short local update window is available only after a gated proof.
            # Local verification does not attest to backend session acceptance.
            if (self._get_user_model_dir(user_id) / "recovery_auth.json").exists():
                checked = SchnorrVerifier(group=self.group).verify_proof(
                    proof, prover.public_key_Y, enforce_challenge_registry=False)
                if checked.is_valid:
                    self._verified_until[user_id] = time.monotonic() + self.ticket_ttl_seconds
            proof_dict = proof.to_dict()
        finally:
            # Overwrite transient reference
            del private_x

        return proof_dict

    # ------------------------------------------------------------------
    # 5. Local Profile Status & Trusted Adaptation
    # ------------------------------------------------------------------
    def get_profile_status(self, user_id: str) -> Dict[str, Any]:
        """Returns baseline and adaptive profile status, version, and drift stats."""
        artifacts = self.load_user_artifacts(user_id)
        adaptive_mgr: AdaptiveLearningManager = artifacts["adaptive_mgr"]

        base = adaptive_mgr.baseline_profile
        adapt = adaptive_mgr.adaptive_profile

        return {
            "status": "success",
            "user_id": user_id,
            "baseline_profile": {
                "sample_count": base.sample_count,
                "created_at": base.created_at,
                "tamper_hash": base.tamper_hash,
                "feature_count": len(base.feature_names)
            },
            "adaptive_profile": {
                "version": adapt.version,
                "update_count": adapt.update_count,
                "alpha": adapt.alpha,
                "last_updated_at": adapt.last_updated_at,
                "update_history_length": len(adapt.update_history)
            },
            "candidate_buffer_count": len(adaptive_mgr.candidate_buffer),
            "key_present": self.key_store.has_key(user_id)
        }

    def apply_trusted_adaptation(
        self,
        user_id: str,
        features: Union[Dict[str, float], List[float]],
        trusted_factor_type: str,
        trusted_factor_secret: str
    ) -> Dict[str, Any]:
        """
        Submits trusted sample to trigger controlled TABA adaptation.
        Validates recovery credential or trusted factor token.
        """
        artifacts = self.load_user_artifacts(user_id)
        adaptive_mgr: AdaptiveLearningManager = artifacts["adaptive_mgr"]
        feature_names = artifacts["feature_names"]

        # Validate recovery key / trusted token if registered
        user_model_dir = self._get_user_model_dir(user_id)
        rec_file = user_model_dir / "recovery_auth.json"
        trusted_factor_verified = False

        if rec_file.exists() and trusted_factor_type == TrustedFactorType.RECOVERY_KEY and isinstance(trusted_factor_secret, str):
            with open(rec_file, "r", encoding="utf-8") as f:
                rec_data = json.load(f)
            salt = bytes.fromhex(rec_data["salt_hex"])
            expected_hash = rec_data["hash"]
            if "iterations" in rec_data:
                computed_hash = hashlib.pbkdf2_hmac(
                    "sha256", trusted_factor_secret.encode(), salt, rec_data["iterations"]
                ).hex()
            else:
                computed_hash = hashlib.sha256(salt + trusted_factor_secret.encode()).hexdigest()
            if secrets.compare_digest(computed_hash, expected_hash):
                trusted_factor_verified = True
        if not trusted_factor_verified:
            return {
                "status": "error",
                "message": "Trusted factor verification failed: Invalid recovery secret or security token.",
                "adapted": False
            }

        if isinstance(features, dict):
            feat_dict = features.get("features", features)
            clean_feats = {fn: float(feat_dict.get(fn, 0.0)) for fn in feature_names}
        else:
            clean_feats = {fn: float(features[i]) for i, fn in enumerate(feature_names)}

        recent_proof = time.monotonic() < self._verified_until.get(user_id, 0)
        if not recent_proof:
            return {"status": "error", "message": "Recent local authentication required.", "adapted": False}
        if not all(np.isfinite(v) for v in clean_feats.values()):
            raise ValueError("Invalid timing data.")
        result = adaptive_mgr.process_typing_sample(
            features=clean_feats,
            crypto_verified=recent_proof,
            ml_decision=HybridAuthenticationDecision.GENUINE,
            trusted_factor_verified=True,
            trusted_factor_type=trusted_factor_type
        )

        if result.get("adapted"):
            self._verified_until.pop(user_id, None)
            user_profile_dir = self._get_user_profile_dir(user_id)
            adaptive_mgr.save_profiles(user_profile_dir)

        return {
            "status": "success",
            "adaptation_result": result
        }

    def rollback_profile(self, user_id: str, target_version: Optional[int] = None) -> Dict[str, Any]:
        """Rolls back the adaptive profile to immutable baseline or a specific version."""
        artifacts = self.load_user_artifacts(user_id)
        adaptive_mgr: AdaptiveLearningManager = artifacts["adaptive_mgr"]

        if target_version is None:
            rolled = adaptive_mgr.rollback_to_baseline()
        else:
            rolled = adaptive_mgr.rollback_to_version(target_version)

        user_profile_dir = self._get_user_profile_dir(user_id)
        adaptive_mgr.save_profiles(user_profile_dir)

        return {
            "status": "success",
            "user_id": user_id,
            "version": adaptive_mgr.adaptive_profile.version,
            "update_count": adaptive_mgr.adaptive_profile.update_count,
            "message": "Profile successfully rolled back."
        }
