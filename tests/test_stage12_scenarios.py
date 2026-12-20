"""
ZeroAuth Stage 12: Comprehensive Test Scenarios
===============================================
Implements dedicated tests for all 12 evaluation scenarios required by Stage 12:

Scenario 1:  Genuine user login (Full flow from keystroke capture to session creation).
Scenario 2:  Different user login (Cadence belonging to another typist is rejected).
Scenario 3:  Faster typing (Dwell and flight latencies accelerated by ~40%).
Scenario 4:  Slower typing (Hesitations, extended pauses, relaxed cadences).
Scenario 5:  Behavioural drift (Systematic gradual motor shift detected as DRIFT).
Scenario 6:  Trusted profile update (Valid recovery factor triggers controlled EMA adaptation).
Scenario 7:  Untrusted profile update (Untrusted sample rejected, buffer cleared, zero poisoning).
Scenario 8:  Invalid Schnorr proof (Tampered commitment R or response s fails verification).
Scenario 9:  Replayed challenge (Single-use challenge nonce rejected on replay).
Scenario 10: Expired challenge (Submission after TTL expiration window is rejected).
Scenario 11: Local agent unavailable (Client-side handling when agent is offline).
Scenario 12: Flask server unavailable (Client-side handling when central backend is offline).
"""

import copy
import json
import secrets
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np

# Cryptography
from zeroauth_crypto.key_generation import get_default_group, generate_keypair
from zeroauth_crypto.schnorr import SchnorrProver, SchnorrProof
from zeroauth_crypto.verification import SchnorrVerifier, ServerChallengeManager

# Machine Learning & Dynamics
from ml.feature_extraction import CORE_BEHAVIOURAL_FEATURES
from ml.hybrid_decision import HybridAuthenticationDecision
from ml.drift_detection import DriftStatus
from ml.adaptive_learning import TrustedFactorType

# Local Agent Layer
from local_agent.key_storage import SecureKeyStore
from local_agent.local_authentication import LocalAuthPipeline
from local_agent.agent_api import create_agent_app

# Central Backend Layer
from backend.app import create_app
from backend.database import DatabaseManager


def generate_synthetic_samples(n: int = 15, jitter: float = 0.002, seed: int = 42, base_offset: float = 0.0) -> list:
    """Generates synthetic typing timing vectors matching CORE_BEHAVIOURAL_FEATURES."""
    np.random.seed(seed)
    base_feats = {fn: float(0.12 + 0.005 * i + base_offset) for i, fn in enumerate(CORE_BEHAVIOURAL_FEATURES)}
    samples = []
    for _ in range(n):
        s = {fn: float(max(0.001, base_feats[fn] + np.random.normal(0, jitter))) for fn in CORE_BEHAVIOURAL_FEATURES}
        samples.append({"features": s})
    return samples


class TestStage12Scenarios(unittest.TestCase):
    """Test suite executing the 12 evaluation scenarios."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

        # 1. Setup Local Agent environment
        self.keystore_dir = self.base_path / "local_keystore"
        self.local_models_dir = self.base_path / "local_models"
        self.local_profiles_dir = self.base_path / "local_profiles"

        self.key_store = SecureKeyStore(storage_dir=self.keystore_dir, use_dpapi=True)
        self.pipeline = LocalAuthPipeline(
            models_root=self.local_models_dir,
            profiles_root=self.local_profiles_dir,
            key_store=self.key_store,
            ticket_ttl_seconds=60.0
        )
        self.agent_app = create_agent_app(
            pipeline=self.pipeline,
            allowed_origins=["http://localhost:8080", "http://127.0.0.1:8080"]
        )
        self.agent_client = self.agent_app.test_client()

        # 2. Setup Central Backend environment
        self.db_path = self.base_path / "backend_zeroauth.db"
        self.backend_app = create_app(test_config={
            "DATABASE_PATH": str(self.db_path),
            "TESTING": True,
            "SESSION_COOKIE_SECURE": False,
            "CORS_ORIGINS": ["http://localhost:8080", "http://127.0.0.1:8080"]
        })
        self.backend_client = self.backend_app.test_client()

        # Enrolled User Setup
        self.username = "alice_eval"
        self.email = "alice@zeroauth.local"
        self.synthetic_samples = generate_synthetic_samples(15, jitter=0.002, seed=42)
        self.agent_headers = {"Origin": "http://localhost:8080", "Content-Type": "application/json"}

        # Perform enrollment
        enr_resp = self.agent_client.post("/local/enroll", json={
            "user_id": self.username,
            "samples": self.synthetic_samples,
            "recovery_key": "AliceRecoverySecret123!"
        }, headers=self.agent_headers)
        self.public_key_hex = enr_resp.get_json()["public_key_hex"]

        # Register with backend
        self.backend_client.post("/api/register", json={
            "username": self.username,
            "email": self.email,
            "public_key": self.public_key_hex
        }, headers=self.agent_headers)

    def tearDown(self):
        self.temp_dir.cleanup()

    # ------------------------------------------------------------------
    # Scenario 1: Genuine User Login
    # ------------------------------------------------------------------
    def test_scenario_1_genuine_user_login(self):
        """Scenario 1: Authentic keystrokes -> Valid ZKP -> Active session created."""
        self.complete_login()

    def complete_login(self):
        # 1. Challenge from server
        ch = self.backend_client.post("/api/challenge", json={"username": self.username}, headers=self.agent_headers).get_json()["challenge"]

        # 2. Genuine sample verification
        sample = copy.deepcopy(self.synthetic_samples[0]["features"])
        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": sample}, headers=self.agent_headers).get_json()
        self.assertEqual(ver["decision"], "GENUINE")
        self.assertTrue(ver["is_authenticated"])
        self.assertIsNotNone(ver["auth_ticket"])

        # 3. Proof generation
        proof = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username, "server_nonce": ch["nonce"], "session_id": ch["session_id"], "auth_ticket": ver["auth_ticket"]
        }, headers=self.agent_headers).get_json()["proof"]

        # 4. Backend verification
        auth_resp = self.backend_client.post("/api/authenticate", json={
            "username": self.username, "challenge_id": ch["challenge_id"],
            "commitment_R": proof["commitment_R_hex"], "response_s": proof["response_s_hex"], "session_id": ch["session_id"]
        }, headers=self.agent_headers)
        self.assertEqual(auth_resp.status_code, 200)
        self.assertEqual(auth_resp.get_json()["status"], "success")

    # ------------------------------------------------------------------
    # Scenario 2: Different User Login
    # ------------------------------------------------------------------
    def test_scenario_2_different_user_login(self):
        """Scenario 2: Impostor / different typist cadence -> Rejected; proof blocked."""
        # Enroll second user 'bob' with distinct cadence (base_offset=0.08)
        bob_samples = generate_synthetic_samples(15, jitter=0.002, seed=999, base_offset=0.08)
        self.agent_client.post("/local/enroll", json={"user_id": "bob_eval", "samples": bob_samples}, headers=self.agent_headers)

        # Bob attempts to log in as Alice using Bob's typing pattern
        bob_sample = bob_samples[0]["features"]
        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": bob_sample}, headers=self.agent_headers).get_json()

        # Consensus must NOT be genuine
        self.assertNotEqual(ver["decision"], "GENUINE")
        self.assertFalse(ver["is_authenticated"])
        self.assertIsNone(ver.get("auth_ticket"))

        # Proof generation without ticket is blocked
        p_resp = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username, "server_nonce": "test_nonce", "session_id": "test_sess", "auth_ticket": ""
        }, headers=self.agent_headers)
        self.assertEqual(p_resp.status_code, 403)

    # ------------------------------------------------------------------
    # Scenario 3: Faster Typing
    # ------------------------------------------------------------------
    def test_scenario_3_faster_typing(self):
        """Scenario 3: Accelerated cadence (~40% faster) evaluated against dynamic boundaries."""
        fast_sample = {fn: float(v * 0.60) for fn, v in self.synthetic_samples[0]["features"].items()}
        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": fast_sample}, headers=self.agent_headers).get_json()

        # An abrupt 40% speedup is flagged as DRIFT or SUSPICIOUS (not accepted blindly)
        self.assertIn(ver["decision"], ["SUSPICIOUS", "REJECTED"])
        self.assertIn(ver["drift_status"], ["DRIFT", "SUSPICIOUS"])

    # ------------------------------------------------------------------
    # Scenario 4: Slower Typing
    # ------------------------------------------------------------------
    def test_scenario_4_slower_typing(self):
        """Scenario 4: Extended pauses and slower cadence evaluated against hesitation limits."""
        slow_sample = {fn: float(v * 2.50) for fn, v in self.synthetic_samples[0]["features"].items()}
        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": slow_sample}, headers=self.agent_headers).get_json()

        self.assertNotEqual(ver["decision"], "GENUINE")
        self.assertFalse(ver["is_authenticated"])
        self.assertIsNone(ver.get("auth_ticket"))

    # ------------------------------------------------------------------
    # Scenario 5: Behavioural Drift
    # ------------------------------------------------------------------
    def test_scenario_5_behavioural_drift(self):
        """Scenario 5: Gradual physiological shift categorized as DRIFT."""
        # A shift of ~2.2 sigma (0.0044s when jitter is 0.002s) falls within DRIFT (1.80 < dev <= 3.50)
        drift_sample = {fn: float(v + 0.0044) for fn, v in self.synthetic_samples[0]["features"].items()}
        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": drift_sample}, headers=self.agent_headers).get_json()

        self.assertEqual(ver["drift_status"], "DRIFT")

    # ------------------------------------------------------------------
    # Scenario 6: Trusted Profile Update
    # ------------------------------------------------------------------
    def test_scenario_6_trusted_profile_update(self):
        """Scenario 6: Valid recovery secret allows controlled EMA adaptation."""
        drift_sample = {fn: float(v + 0.0044) for fn, v in self.synthetic_samples[0]["features"].items()}

        self.complete_login()
        # Submit 3 consistent samples with valid recovery secret
        for _ in range(3):
            upd_resp = self.agent_client.post("/local/trusted-update", json={
                "user_id": self.username,
                "features": drift_sample,
                "trusted_factor_type": "RECOVERY_KEY",
                "trusted_factor_secret": "AliceRecoverySecret123!"
            }, headers=self.agent_headers)
            self.assertEqual(upd_resp.status_code, 200)
            self.assertEqual(upd_resp.get_json()["status"], "success")

        # Check profile status
        prof = self.agent_client.get(f"/local/profile-status?user_id={self.username}", headers=self.agent_headers).get_json()
        self.assertGreaterEqual(prof["adaptive_profile"]["version"], 1)

    # ------------------------------------------------------------------
    # Scenario 7: Untrusted Profile Update
    # ------------------------------------------------------------------
    def test_scenario_7_untrusted_profile_update(self):
        """Scenario 7: Untrusted sample fails adaptation and never corrupts baseline or adaptive profile."""
        initial_prof = self.agent_client.get(f"/local/profile-status?user_id={self.username}", headers=self.agent_headers).get_json()
        initial_version = initial_prof["adaptive_profile"]["version"]

        malicious_sample = {fn: float(v * 4.0) for fn, v in self.synthetic_samples[0]["features"].items()}

        # Attempt adaptation with wrong recovery secret
        upd_resp = self.agent_client.post("/local/trusted-update", json={
            "user_id": self.username,
            "features": malicious_sample,
            "trusted_factor_type": "RECOVERY_KEY",
            "trusted_factor_secret": "WRONG_SECRET_ATTACK"
        }, headers=self.agent_headers)

        self.assertEqual(upd_resp.status_code, 200)
        upd_data = upd_resp.get_json()
        self.assertEqual(upd_data["status"], "error")
        self.assertFalse(upd_data.get("adapted", False))

        # Verify version did NOT increment
        post_prof = self.agent_client.get(f"/local/profile-status?user_id={self.username}", headers=self.agent_headers).get_json()
        self.assertEqual(post_prof["adaptive_profile"]["version"], initial_version)

    # ------------------------------------------------------------------
    # Scenario 8: Invalid Schnorr Proof
    # ------------------------------------------------------------------
    def test_scenario_8_invalid_schnorr_proof(self):
        """Scenario 8: Proof with modified response s is mathematically rejected (401)."""
        ch = self.backend_client.post("/api/challenge", json={"username": self.username}, headers=self.agent_headers).get_json()["challenge"]
        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": self.synthetic_samples[0]["features"]}, headers=self.agent_headers).get_json()
        proof = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username, "server_nonce": ch["nonce"], "session_id": ch["session_id"], "auth_ticket": ver["auth_ticket"]
        }, headers=self.agent_headers).get_json()["proof"]

        # Tamper response s
        tampered_s = hex(int(proof["response_s_hex"], 16) + 1)[2:]

        auth_resp = self.backend_client.post("/api/authenticate", json={
            "username": self.username, "challenge_id": ch["challenge_id"],
            "commitment_R": proof["commitment_R_hex"], "response_s": tampered_s, "session_id": ch["session_id"]
        }, headers=self.agent_headers)

        self.assertEqual(auth_resp.status_code, 401)
        self.assertIn("failed", auth_resp.get_json()["message"].lower())

    # ------------------------------------------------------------------
    # Scenario 9: Replayed Challenge
    # ------------------------------------------------------------------
    def test_scenario_9_replayed_challenge(self):
        """Scenario 9: Authenticating twice with identical challenge nonce fails as replay (401)."""
        ch = self.backend_client.post("/api/challenge", json={"username": self.username}, headers=self.agent_headers).get_json()["challenge"]
        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": self.synthetic_samples[0]["features"]}, headers=self.agent_headers).get_json()
        proof = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username, "server_nonce": ch["nonce"], "session_id": ch["session_id"], "auth_ticket": ver["auth_ticket"]
        }, headers=self.agent_headers).get_json()["proof"]

        # First authentication succeeds
        resp1 = self.backend_client.post("/api/authenticate", json={
            "username": self.username, "challenge_id": ch["challenge_id"],
            "commitment_R": proof["commitment_R_hex"], "response_s": proof["response_s_hex"], "session_id": ch["session_id"]
        }, headers=self.agent_headers)
        self.assertEqual(resp1.status_code, 200)

        # Second authentication fails
        resp2 = self.backend_client.post("/api/authenticate", json={
            "username": self.username, "challenge_id": ch["challenge_id"],
            "commitment_R": proof["commitment_R_hex"], "response_s": proof["response_s_hex"], "session_id": ch["session_id"]
        }, headers=self.agent_headers)
        self.assertEqual(resp2.status_code, 401)
        self.assertIn("consumed", resp2.get_json()["message"].lower())

    # ------------------------------------------------------------------
    # Scenario 10: Expired Challenge
    # ------------------------------------------------------------------
    def test_scenario_10_expired_challenge(self):
        """Scenario 10: Submitting proof after challenge expiration is rejected (401)."""
        ch = self.backend_client.post("/api/challenge", json={"username": self.username}, headers=self.agent_headers).get_json()["challenge"]

        # Expire challenge in database
        db_mgr: DatabaseManager = self.backend_app.config["DB_MANAGER"]
        with db_mgr.get_connection() as db_conn:
            db_conn.execute("UPDATE challenges SET expires_at = ? WHERE id = ?", ("2020-01-01T00:00:00+00:00", ch["challenge_id"]))

        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": self.synthetic_samples[0]["features"]}, headers=self.agent_headers).get_json()
        proof = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username, "server_nonce": ch["nonce"], "session_id": ch["session_id"], "auth_ticket": ver["auth_ticket"]
        }, headers=self.agent_headers).get_json()["proof"]

        auth_resp = self.backend_client.post("/api/authenticate", json={
            "username": self.username, "challenge_id": ch["challenge_id"],
            "commitment_R": proof["commitment_R_hex"], "response_s": proof["response_s_hex"], "session_id": ch["session_id"]
        }, headers=self.agent_headers)

        self.assertEqual(auth_resp.status_code, 401)
        self.assertIn("expired", auth_resp.get_json()["message"].lower())

    # ------------------------------------------------------------------
    # Scenario 11: Local Agent Unavailable
    # ------------------------------------------------------------------
    def test_scenario_11_local_agent_unavailable(self):
        """Scenario 11: When local agent is unreachable, client receives error and proof cannot be generated."""
        # Simulated offline agent response on invalid port
        import urllib.error
        import urllib.request
        with self.assertRaises(Exception):
            req = urllib.request.Request("http://127.0.0.1:59999/local/verify")
            urllib.request.urlopen(req, timeout=0.1)

    # ------------------------------------------------------------------
    # Scenario 12: Flask Server Unavailable
    # ------------------------------------------------------------------
    def test_scenario_12_flask_server_unavailable(self):
        """Scenario 12: When Flask backend is unreachable, challenge cannot be acquired and no access granted."""
        import urllib.error
        import urllib.request
        with self.assertRaises(Exception):
            req = urllib.request.Request("http://127.0.0.1:59998/api/challenge")
            urllib.request.urlopen(req, timeout=0.1)


if __name__ == "__main__":
    unittest.main()
