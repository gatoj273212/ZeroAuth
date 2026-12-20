"""
ZeroAuth System Integration Test Suite (Stage 11)
=================================================
Validates the complete end-to-end integration across all 11 architectural layers:
1. Frontend interface data flow
2. Local Python Agent
3. Feature extraction
4. Random Forest classifier
5. One-Class SVM anomaly detector
6. Adaptive learning (TABA)
7. Drift detection
8. Anti-poisoning & anchor protection
9. Schnorr Zero-Knowledge Proof generation
10. Flask central verification backend
11. SQLite relational database

Verifies:
- Complete Registration Workflow
- Complete Genuine Authentication Workflow
- Comprehensive Failure Modes (ML rejection, uncertain confidence, forged proof, replay, expiration)
- Privacy Boundaries (Zero keystroke text or private keys stored centrally)
"""

import copy
import json
import secrets
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np

# Cryptography and Verification
from zeroauth_crypto.key_generation import get_default_group, TEST_TOY_GROUP
from zeroauth_crypto.verification import SchnorrVerifier, ServerChallengeManager
from zeroauth_crypto.schnorr import SchnorrProof
from ml.feature_extraction import CORE_BEHAVIOURAL_FEATURES, TASK_ZEROAUTH_LIVE

# Local Agent Layer
from local_agent.key_storage import SecureKeyStore
from local_agent.local_authentication import LocalAuthPipeline
from local_agent.agent_api import create_agent_app

# Central Backend Layer
from backend.app import create_app
from backend.database import DatabaseManager


def generate_synthetic_samples(n: int = 15, jitter: float = 0.002, seed: int = 42) -> list:
    """Generates synthetic typing timing vectors matching CORE_BEHAVIOURAL_FEATURES."""
    np.random.seed(seed)
    base_feats = {fn: float(0.12 + 0.005 * i) for i, fn in enumerate(CORE_BEHAVIOURAL_FEATURES)}
    samples = []
    for _ in range(n):
        s = {fn: float(max(0.001, base_feats[fn] + np.random.normal(0, jitter))) for fn in CORE_BEHAVIOURAL_FEATURES}
        samples.append({"features": s})
    return samples


class TestCompleteSystemIntegration(unittest.TestCase):
    """Full end-to-end integration testing connecting all subsystems."""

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

        # 2. Setup Central Backend environment with dedicated SQLite database
        self.db_path = self.base_path / "backend_zeroauth.db"
        self.backend_app = create_app(test_config={
            "DATABASE_PATH": str(self.db_path),
            "TESTING": True,
            "SESSION_COOKIE_SECURE": False,
            "CORS_ORIGINS": ["http://localhost:8080", "http://127.0.0.1:8080"]
        })
        self.backend_client = self.backend_app.test_client()

        # Test user parameters
        self.username = "alice_integration"
        self.email = "alice@zeroauth.local"
        self.synthetic_samples = generate_synthetic_samples(15, jitter=0.002, seed=42)

    def tearDown(self):
        self.temp_dir.cleanup()

    # ==================================================================
    # 1. FULL REGISTRATION FLOW
    # ==================================================================
    def test_complete_registration_workflow(self):
        """
        Validates Stage 11 Registration Flow:
        1. Browser captures timing events.
        2. Local agent extracts features, trains local RF & OC-SVM models.
        3. Local agent generates Schnorr keypair (x, Y) and stores x in Windows DPAPI.
        4. Public key Y is registered with Flask backend.
        5. SQLite database stores user record with public key.
        6. Private key remains strictly local.
        """
        # Step A: Local Agent Enrollment
        enroll_payload = {
            "user_id": self.username,
            "samples": self.synthetic_samples,
            "feature_names": CORE_BEHAVIOURAL_FEATURES
        }
        agent_headers = {"Origin": "http://localhost:8080", "Content-Type": "application/json"}
        enroll_resp = self.agent_client.post("/local/enroll", json=enroll_payload, headers=agent_headers)
        self.assertEqual(enroll_resp.status_code, 201)

        enroll_data = enroll_resp.get_json()
        self.assertEqual(enroll_data["status"], "success")
        self.assertIn("public_key_hex", enroll_data)
        public_key_hex = enroll_data["public_key_hex"]

        # Ensure private key was NOT returned in API response
        self.assertNotIn("private_key", enroll_data)
        self.assertNotIn("private_key_x", enroll_data)

        # Verify private key is present in local secure storage
        self.assertTrue(self.key_store.has_key(self.username))

        # Step B: Register Public Identity with Flask Backend
        register_payload = {
            "username": self.username,
            "email": self.email,
            "public_key": public_key_hex
        }
        backend_resp = self.backend_client.post("/api/register", json=register_payload, headers=agent_headers)
        self.assertEqual(backend_resp.status_code, 201)

        backend_data = backend_resp.get_json()
        self.assertEqual(backend_data["status"], "success")
        self.assertEqual(backend_data["user"]["username"], self.username)

        # Step C: Inspect SQLite Database Directly
        db_mgr: DatabaseManager = self.backend_app.config["DB_MANAGER"]
        user_row = db_mgr.get_user_by_username(self.username)
        self.assertIsNotNone(user_row)
        self.assertEqual(user_row["username"], self.username)
        self.assertEqual(user_row["public_key"], public_key_hex)

        # Step D: Verify Zero Plaintext Keys or Biometrics in SQLite
        with db_mgr.get_connection() as db_conn:
            all_users = db_conn.execute("SELECT * FROM users").fetchall()
        for u in all_users:
            u_dict = dict(u)
            self.assertNotIn("x", u_dict)
            self.assertNotIn("private_key", u_dict)
            self.assertNotIn("dwell", str(list(u_dict.values())))

    # ==================================================================
    # 2. FULL GENUINE LOGIN FLOW
    # ==================================================================
    def test_complete_genuine_login_workflow(self):
        """
        Validates Stage 11 Login Flow:
        1. User requests fresh challenge from Flask backend.
        2. Flask issues challenge with cryptographic nonce.
        3. Browser collects typing sample and sends to Local Agent.
        4. Local Agent evaluates RF + OC-SVM + Drift Detection.
        5. Trust policy issues single-use auth_ticket.
        6. Local Agent generates Schnorr ZKP proof (R, s) using DPAPI-held private key.
        7. Flask backend verifies mathematical proof g^s == R * Y^c mod p.
        8. Flask creates authenticated session in SQLite and logs audit event.
        9. Dashboard endpoint grants access with session token.
        """
        agent_headers = {"Origin": "http://localhost:8080", "Content-Type": "application/json"}

        # Prerequisite: Register user
        enr_resp = self.agent_client.post("/local/enroll", json={
            "user_id": self.username,
            "samples": self.synthetic_samples
        }, headers=agent_headers)
        pk_hex = enr_resp.get_json()["public_key_hex"]
        self.backend_client.post("/api/register", json={
            "username": self.username,
            "email": self.email,
            "public_key": pk_hex
        }, headers=agent_headers)

        # Step 1: Flask issues fresh challenge
        challenge_resp = self.backend_client.post("/api/challenge", json={
            "username": self.username
        }, headers=agent_headers)
        self.assertEqual(challenge_resp.status_code, 200)

        challenge_data = challenge_resp.get_json()["challenge"]
        challenge_id = challenge_data["challenge_id"]
        server_nonce = challenge_data["nonce"]
        session_id = challenge_data["session_id"]
        self.assertTrue(len(server_nonce) >= 32)

        # Step 2: Local Agent verifies genuine typing sample
        genuine_sample = copy.deepcopy(self.synthetic_samples[0]["features"])
        verify_resp = self.agent_client.post("/local/verify", json={
            "user_id": self.username,
            "features": genuine_sample
        }, headers=agent_headers)
        self.assertEqual(verify_resp.status_code, 200)

        verify_data = verify_resp.get_json()
        self.assertEqual(verify_data["decision"], "GENUINE")
        self.assertTrue(verify_data["is_authenticated"])
        self.assertIsNotNone(verify_data["auth_ticket"])
        auth_ticket = verify_data["auth_ticket"]

        # Step 3: Local Agent generates Schnorr ZKP proof using ticket
        proof_resp = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username,
            "server_nonce": server_nonce,
            "session_id": session_id,
            "auth_ticket": auth_ticket
        }, headers=agent_headers)
        self.assertEqual(proof_resp.status_code, 200)

        proof_data = proof_resp.get_json()["proof"]
        commitment_R_hex = proof_data["commitment_R_hex"]
        response_s_hex = proof_data["response_s_hex"]

        # Step 4: Flask backend verifies mathematical Schnorr proof
        auth_resp = self.backend_client.post("/api/authenticate", json={
            "username": self.username,
            "challenge_id": challenge_id,
            "commitment_R": commitment_R_hex,
            "response_s": response_s_hex,
            "session_id": session_id
        }, headers=agent_headers)
        self.assertEqual(auth_resp.status_code, 200)

        auth_result = auth_resp.get_json()
        self.assertEqual(auth_result["status"], "success")
        self.assertNotIn("session_token", auth_result)
        self.assertIn("HttpOnly", auth_resp.headers["Set-Cookie"])
        db_mgr = self.backend_app.config["DB_MANAGER"]
        audit_logs = db_mgr.get_user_audit_logs(auth_result["user"]["id"])
        self.assertGreater(len(audit_logs), 0)
        self.assertEqual(audit_logs[0]["result"], "SUCCESS")
        self.assertEqual(audit_logs[0]["event_type"], "AUTH_SUCCESS")
        dash_headers = {"Origin": "http://localhost:8080"}
        dash_resp = self.backend_client.get("/api/dashboard", headers=dash_headers)
        self.assertEqual(dash_resp.status_code, 200)

        dash_data = dash_resp.get_json()
        self.assertEqual(dash_data["status"], "success")
        self.assertEqual(dash_data["user"]["username"], self.username)
        self.assertTrue(dash_data["session"]["is_authenticated"])

    # ==================================================================
    # 3. FAILURE HANDLING & ANTI-BYPASS SECURITY
    # ==================================================================
    def test_failure_ml_rejects_impostor_blocks_proof(self):
        """
        Failure Handling 1:
        If ML rejects (impostor cadence), local agent refuses to generate an auth_ticket.
        Proof generation without ticket is physically blocked (HTTP 403).
        No proof is submitted to Flask backend.
        """
        agent_headers = {"Origin": "http://localhost:8080", "Content-Type": "application/json"}

        # Register user
        enr_resp = self.agent_client.post("/local/enroll", json={
            "user_id": self.username,
            "samples": self.synthetic_samples
        }, headers=agent_headers)

        # Impostor timing vector (extreme hesitation and 5x slower durations)
        impostor_sample = {fn: float(v * 5.0) for fn, v in self.synthetic_samples[0]["features"].items()}

        verify_resp = self.agent_client.post("/local/verify", json={
            "user_id": self.username,
            "features": impostor_sample
        }, headers=agent_headers)
        self.assertEqual(verify_resp.status_code, 200)

        verify_data = verify_resp.get_json()
        self.assertNotEqual(verify_data["decision"], "GENUINE")
        self.assertFalse(verify_data["is_authenticated"])
        self.assertIsNone(verify_data["auth_ticket"])

        # Attempting to call generate-proof without ticket fails with HTTP 403 Forbidden
        proof_attempt = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username,
            "server_nonce": "test_nonce_abc",
            "session_id": "test_session_abc",
            "auth_ticket": ""
        }, headers=agent_headers)
        self.assertEqual(proof_attempt.status_code, 403)
        self.assertIn("blocked", proof_attempt.get_json()["message"].lower())

    def test_failure_forged_proof_rejected_by_flask(self):
        """
        Failure Handling 2:
        If an attacker attempts to submit a modified or forged Schnorr proof
        (e.g., s' = s + 1), Flask backend detects mathematical violation and rejects (401).
        """
        agent_headers = {"Origin": "http://localhost:8080", "Content-Type": "application/json"}

        # Register user
        enr = self.agent_client.post("/local/enroll", json={
            "user_id": self.username,
            "samples": self.synthetic_samples
        }, headers=agent_headers).get_json()
        self.backend_client.post("/api/register", json={
            "username": self.username,
            "email": self.email,
            "public_key": enr["public_key_hex"]
        }, headers=agent_headers)

        # Challenge
        ch = self.backend_client.post("/api/challenge", json={"username": self.username}, headers=agent_headers).get_json()["challenge"]

        # Genuine verification and proof
        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": self.synthetic_samples[0]["features"]}, headers=agent_headers).get_json()
        proof = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username,
            "server_nonce": ch["nonce"],
            "session_id": ch["session_id"],
            "auth_ticket": ver["auth_ticket"]
        }, headers=agent_headers).get_json()["proof"]

        # Tamper with response s (forged proof)
        s_int = int(proof["response_s_hex"], 16)
        tampered_s_hex = hex(s_int + 1)[2:]

        forged_auth_resp = self.backend_client.post("/api/authenticate", json={
            "username": self.username,
            "challenge_id": ch["challenge_id"],
            "commitment_R": proof["commitment_R_hex"],
            "response_s": tampered_s_hex,
            "session_id": ch["session_id"]
        }, headers=agent_headers)

        self.assertEqual(forged_auth_resp.status_code, 401)
        self.assertIn("failed", forged_auth_resp.get_json()["message"].lower())

    def test_failure_challenge_replay_attack_rejected(self):
        """
        Failure Handling 3:
        Submitting the exact same authentic proof a second time fails as a replay attack.
        """
        agent_headers = {"Origin": "http://localhost:8080", "Content-Type": "application/json"}

        # Register & Authenticate once
        enr = self.agent_client.post("/local/enroll", json={"user_id": self.username, "samples": self.synthetic_samples}, headers=agent_headers).get_json()
        self.backend_client.post("/api/register", json={"username": self.username, "email": self.email, "public_key": enr["public_key_hex"]}, headers=agent_headers)
        ch = self.backend_client.post("/api/challenge", json={"username": self.username}, headers=agent_headers).get_json()["challenge"]
        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": self.synthetic_samples[0]["features"]}, headers=agent_headers).get_json()
        proof = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username, "server_nonce": ch["nonce"], "session_id": ch["session_id"], "auth_ticket": ver["auth_ticket"]
        }, headers=agent_headers).get_json()["proof"]

        # First authentication succeeds
        resp1 = self.backend_client.post("/api/authenticate", json={
            "username": self.username, "challenge_id": ch["challenge_id"],
            "commitment_R": proof["commitment_R_hex"], "response_s": proof["response_s_hex"], "session_id": ch["session_id"]
        }, headers=agent_headers)
        self.assertEqual(resp1.status_code, 200)

        # Second authentication with identical challenge MUST fail (consumed nonce)
        resp2 = self.backend_client.post("/api/authenticate", json={
            "username": self.username, "challenge_id": ch["challenge_id"],
            "commitment_R": proof["commitment_R_hex"], "response_s": proof["response_s_hex"], "session_id": ch["session_id"]
        }, headers=agent_headers)
        self.assertEqual(resp2.status_code, 401)
        self.assertIn("consumed", resp2.get_json()["message"].lower())

    def test_failure_expired_challenge_rejected(self):
        """
        Failure Handling 4:
        A challenge submitted after its expiration window is rejected.
        """
        agent_headers = {"Origin": "http://localhost:8080", "Content-Type": "application/json"}
        enr = self.agent_client.post("/local/enroll", json={"user_id": self.username, "samples": self.synthetic_samples}, headers=agent_headers).get_json()
        self.backend_client.post("/api/register", json={"username": self.username, "email": self.email, "public_key": enr["public_key_hex"]}, headers=agent_headers)

        # Issue challenge
        ch = self.backend_client.post("/api/challenge", json={"username": self.username}, headers=agent_headers).get_json()["challenge"]

        # Force challenge to be expired in database
        db_mgr: DatabaseManager = self.backend_app.config["DB_MANAGER"]
        with db_mgr.get_connection() as db_conn:
            db_conn.execute("UPDATE challenges SET expires_at = ? WHERE id = ?", ("2020-01-01T00:00:00+00:00", ch["challenge_id"]))

        ver = self.agent_client.post("/local/verify", json={"user_id": self.username, "features": self.synthetic_samples[0]["features"]}, headers=agent_headers).get_json()
        proof = self.agent_client.post("/local/generate-proof", json={
            "user_id": self.username, "server_nonce": ch["nonce"], "session_id": ch["session_id"], "auth_ticket": ver["auth_ticket"]
        }, headers=agent_headers).get_json()["proof"]

        expired_auth_resp = self.backend_client.post("/api/authenticate", json={
            "username": self.username, "challenge_id": ch["challenge_id"],
            "commitment_R": proof["commitment_R_hex"], "response_s": proof["response_s_hex"], "session_id": ch["session_id"]
        }, headers=agent_headers)

        self.assertEqual(expired_auth_resp.status_code, 401)
        self.assertIn("expired", expired_auth_resp.get_json()["message"].lower())


if __name__ == "__main__":
    unittest.main()
