"""
ZeroAuth Test Suite: Local Python Authentication Agent (Stage 10)
=================================================================
Validates local secure key storage (Windows DPAPI), local ML inference execution,
trust-aware behavioural adaptation, authorization gating for Schnorr ZKP proof generation,
loopback origin restriction, privacy enforcement, and REST API endpoints.
"""

import copy
import json
import secrets
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np

from local_agent.key_storage import SecureKeyStore
from local_agent.local_authentication import LocalAuthPipeline
from local_agent.agent_api import create_agent_app, assert_privacy_compliance
from zeroauth_crypto.key_generation import get_default_group, TEST_TOY_GROUP
from zeroauth_crypto.verification import SchnorrVerifier, ServerChallengeManager
from zeroauth_crypto.schnorr import SchnorrProof
from ml.feature_extraction import CORE_BEHAVIOURAL_FEATURES
from ml.hybrid_decision import HybridAuthenticationDecision
from ml.drift_detection import DriftStatus
from ml.adaptive_learning import TrustedFactorType


def generate_synthetic_samples(n: int = 15, jitter: float = 0.002, seed: int = 42) -> list:
    """Generates synthetic typing timing samples matching CORE_BEHAVIOURAL_FEATURES."""
    np.random.seed(seed)
    base_feats = {fn: float(0.12 + 0.005 * i) for i, fn in enumerate(CORE_BEHAVIOURAL_FEATURES)}
    samples = []
    for _ in range(n):
        s = {fn: float(max(0.001, base_feats[fn] + np.random.normal(0, jitter))) for fn in CORE_BEHAVIOURAL_FEATURES}
        samples.append({"features": s})
    return samples


class TestSecureKeyStore(unittest.TestCase):
    """Tests OS-protected cryptographic key storage using DPAPI and fallback vault."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_dpapi_store_and_retrieve_private_key(self):
        """Verifies storing and retrieving private key using Windows DPAPI."""
        store = SecureKeyStore(storage_dir=self.storage_path, use_dpapi=True)
        user_id = "alice_test"
        private_x = 0x7A8B9C0D1E2F3A4B5C6D7E8F9A0B1C2D3E4F5A6B

        success = store.store_key(user_id, private_x)
        self.assertTrue(success)
        self.assertTrue(store.has_key(user_id))

        recovered_x = store.get_key(user_id)
        self.assertEqual(recovered_x, private_x)

    def test_fallback_vault_store_and_retrieve(self):
        """Verifies storing and retrieving private key using portable fallback vault."""
        store = SecureKeyStore(storage_dir=self.storage_path, use_dpapi=False)
        user_id = "bob_test"
        private_x = 0x123456789ABCDEF0123456789ABCDEF

        success = store.store_key(user_id, private_x)
        self.assertTrue(success)
        self.assertTrue(store.has_key(user_id))

        recovered_x = store.get_key(user_id)
        self.assertEqual(recovered_x, private_x)

    def test_zero_plaintext_key_on_disk(self):
        """CRITICAL: Verifies private key integer is NEVER written as plaintext to disk."""
        store = SecureKeyStore(storage_dir=self.storage_path, use_dpapi=True)
        user_id = "charlie_test"
        private_x = 9876543210987654321

        store.store_key(user_id, private_x)

        # Inspect all files on disk
        for file_path in self.storage_path.glob("*.zkey"):
            content = file_path.read_text(encoding="utf-8")
            self.assertNotIn(str(private_x), content)
            self.assertNotIn(hex(private_x)[2:], content)

    def test_delete_key(self):
        """Verifies key deletion removes file and has_key returns False."""
        store = SecureKeyStore(storage_dir=self.storage_path, use_dpapi=False)
        user_id = "dave_test"
        store.store_key(user_id, 12345)
        self.assertTrue(store.has_key(user_id))

        deleted = store.delete_key(user_id)
        self.assertTrue(deleted)
        self.assertFalse(store.has_key(user_id))
        self.assertIsNone(store.get_key(user_id))

    def test_invalid_key_input_raises_error(self):
        """Verifies invalid private keys are rejected."""
        store = SecureKeyStore(storage_dir=self.storage_path)
        with self.assertRaises(ValueError):
            store.store_key("user", -5)
        with self.assertRaises(ValueError):
            store.store_key("", 12345)


class TestLocalAuthPipeline(unittest.TestCase):
    """Tests local authentication pipeline, ML inference, drift, and authorization gating."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)
        self.models_dir = self.base_path / "models"
        self.profiles_dir = self.base_path / "profiles"
        self.keystore_dir = self.base_path / "keystore"

        self.key_store = SecureKeyStore(storage_dir=self.keystore_dir, use_dpapi=True)
        self.pipeline = LocalAuthPipeline(
            models_root=self.models_dir,
            profiles_root=self.profiles_dir,
            key_store=self.key_store,
            ticket_ttl_seconds=30.0
        )
        self.synthetic_samples = generate_synthetic_samples(15, jitter=0.002, seed=42)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_enroll_user_success(self):
        """Verifies local enrollment trains ML models, stores private key, and returns public key."""
        user_id = "alice_enrolled"
        res = self.pipeline.enroll_user(
            user_id=user_id,
            enrollment_samples=self.synthetic_samples,
            feature_names=CORE_BEHAVIOURAL_FEATURES,
            recovery_key="TestRecoverySecret123!"
        )

        self.assertEqual(res["status"], "ENROLLED")
        self.assertEqual(res["user_id"], user_id)
        self.assertIn("public_key", res)
        self.assertIn("public_key_hex", res)
        self.assertNotIn("private_key", res)
        self.assertNotIn("private_key_x", res)

        # Verify key exists in keystore
        self.assertTrue(self.key_store.has_key(user_id))

        # Verify profile files created
        user_prof_dir = self.profiles_dir / user_id
        self.assertTrue((user_prof_dir / f"{user_id}_baseline_profile.json").exists())
        self.assertTrue((user_prof_dir / f"{user_id}_adaptive_profile.json").exists())

    def test_enroll_user_insufficient_samples_rejected(self):
        """Verifies enrollment fails if fewer than 5 samples are provided."""
        with self.assertRaises(ValueError):
            self.pipeline.enroll_user("too_few", self.synthetic_samples[:4])

    def test_verify_typing_genuine_issues_auth_ticket(self):
        """Verifies genuine typing sample receives GENUINE decision and an auth ticket."""
        user_id = "bob_verifier"
        self.pipeline.enroll_user(user_id, self.synthetic_samples, feature_names=CORE_BEHAVIOURAL_FEATURES)

        # Genuine sample: close to baseline
        genuine_sample = copy.deepcopy(self.synthetic_samples[0]["features"])
        res = self.pipeline.verify_typing(user_id, genuine_sample)

        self.assertEqual(res["decision"], HybridAuthenticationDecision.GENUINE)
        self.assertTrue(res["is_authenticated"])
        self.assertTrue(res["auth_authorized"])
        self.assertIsNotNone(res["auth_ticket"])
        self.assertEqual(res["drift_status"], DriftStatus.NORMAL.value)

    def test_verify_typing_impostor_denies_auth_ticket(self):
        """Verifies impostor typing sample receives REJECTED/SUSPICIOUS and NO auth ticket."""
        user_id = "charlie_impostor_test"
        self.pipeline.enroll_user(user_id, self.synthetic_samples, feature_names=CORE_BEHAVIOURAL_FEATURES)

        # Impostor sample: 4x slower typing speeds and extreme latencies
        impostor_sample = {fn: float(v * 4.0) for fn, v in self.synthetic_samples[0]["features"].items()}
        res = self.pipeline.verify_typing(user_id, impostor_sample)

        self.assertNotEqual(res["decision"], HybridAuthenticationDecision.GENUINE)
        self.assertFalse(res["is_authenticated"])
        self.assertFalse(res["auth_authorized"])
        self.assertIsNone(res["auth_ticket"])

    def test_authorization_gate_blocks_proof_without_ticket(self):
        """CRITICAL: Proof generation is blocked without a valid ticket."""
        user_id = "gate_test_user"
        self.pipeline.enroll_user(user_id, self.synthetic_samples)

        with self.assertRaises(PermissionError) as ctx:
            self.pipeline.generate_schnorr_proof(
                user_id=user_id,
                server_nonce="nonce_123",
                session_id="sess_123",
                auth_ticket=""
            )
        self.assertIn("Missing authorization ticket", str(ctx.exception))

    def test_authorization_gate_blocks_invalid_ticket(self):
        """Verifies fake or non-existent ticket is rejected."""
        user_id = "fake_ticket_user"
        self.pipeline.enroll_user(user_id, self.synthetic_samples)

        with self.assertRaises(PermissionError) as ctx:
            self.pipeline.generate_schnorr_proof(
                user_id=user_id,
                server_nonce="nonce_123",
                session_id="sess_123",
                auth_ticket="deadbeef" * 8
            )
        self.assertIn("Invalid authorization ticket", str(ctx.exception))

    def test_authorization_gate_single_use_ticket_burned(self):
        """CRITICAL: Auth ticket is burned on first use to prevent replay."""
        user_id = "single_use_user"
        enr = self.pipeline.enroll_user(user_id, self.synthetic_samples)
        ver_res = self.pipeline.verify_typing(user_id, self.synthetic_samples[0]["features"])
        ticket = ver_res["auth_ticket"]
        self.assertIsNotNone(ticket)

        # First use succeeds
        proof = self.pipeline.generate_schnorr_proof(
            user_id=user_id,
            server_nonce="nonce_abc",
            session_id="sess_abc",
            auth_ticket=ticket
        )
        self.assertIn("commitment_R", proof)
        self.assertIn("response_s", proof)

        # Second use with exact same ticket MUST fail
        with self.assertRaises(PermissionError) as ctx:
            self.pipeline.generate_schnorr_proof(
                user_id=user_id,
                server_nonce="nonce_def",
                session_id="sess_def",
                auth_ticket=ticket
            )
        self.assertIn("already consumed", str(ctx.exception))

    def test_end_to_end_schnorr_proof_verification(self):
        """Verifies generated Schnorr proof mathematically satisfies the server-side verifier."""
        user_id = "e2e_crypto_user"
        enr = self.pipeline.enroll_user(user_id, self.synthetic_samples)
        ver_res = self.pipeline.verify_typing(user_id, self.synthetic_samples[1]["features"])
        ticket = ver_res["auth_ticket"]

        # Server issues challenge
        cm = ServerChallengeManager()
        ch = cm.issue_challenge(user_id, "session_xyz")

        # Local agent generates proof
        proof_dict = self.pipeline.generate_schnorr_proof(
            user_id=user_id,
            server_nonce=ch.nonce,
            session_id="session_xyz",
            auth_ticket=ticket
        )

        # Server verifies proof
        verifier = SchnorrVerifier(challenge_manager=cm)
        proof_obj = SchnorrProof.from_dict(proof_dict)
        ver_res = verifier.verify_proof(
            proof=proof_obj,
            public_key_Y=enr["public_key"],
            enforce_challenge_registry=True
        )

        self.assertTrue(ver_res.is_valid)
        self.assertIn("mathematically verified", ver_res.rationale)

    def test_trusted_adaptation_and_rollback(self):
        """Verifies trusted profile adaptation via TABA and rollback to baseline."""
        user_id = "adaptive_user"
        recovery_secret = "SecretBackup12345!"
        self.pipeline.enroll_user(
            user_id=user_id,
            enrollment_samples=self.synthetic_samples,
            recovery_key=recovery_secret
        )

        # Moderate 1.2x shifted features
        drifted_sample = {fn: float(v * 1.10) for fn, v in self.synthetic_samples[0]["features"].items()}

        denied = self.pipeline.apply_trusted_adaptation(
            user_id, drifted_sample, TrustedFactorType.RECOVERY_KEY, recovery_secret)
        self.assertFalse(denied["adapted"])
        verification = self.pipeline.verify_typing(user_id, self.synthetic_samples[0]["features"])
        self.pipeline.generate_schnorr_proof(user_id=user_id, server_nonce="local-test",
                                             session_id="test-session", auth_ticket=verification["auth_ticket"])

        # 3 consecutive samples needed for adaptation
        for _ in range(3):
            adapt_res = self.pipeline.apply_trusted_adaptation(
                user_id=user_id,
                features=drifted_sample,
                trusted_factor_type=TrustedFactorType.RECOVERY_KEY,
                trusted_factor_secret=recovery_secret
            )

        self.assertEqual(adapt_res["status"], "success")

        # Verify rollback restores baseline means and records event
        rb_res = self.pipeline.rollback_profile(user_id)
        self.assertEqual(rb_res["status"], "success")
        self.assertGreater(rb_res["version"], 1)

        # Confirm adaptive means match baseline exactly
        artifacts = self.pipeline.load_user_artifacts(user_id)
        base_means = artifacts["adaptive_mgr"].baseline_profile.means
        adapt_means = artifacts["adaptive_mgr"].adaptive_profile.means
        for fn in CORE_BEHAVIOURAL_FEATURES:
            self.assertAlmostEqual(adapt_means[fn], base_means[fn], places=5)


class TestAgentAPIEndpoints(unittest.TestCase):
    """Tests the REST API endpoints and security middlewares of the local agent."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

        self.key_store = SecureKeyStore(storage_dir=self.base_path / "keystore", use_dpapi=True)
        self.pipeline = LocalAuthPipeline(
            models_root=self.base_path / "models",
            profiles_root=self.base_path / "profiles",
            key_store=self.key_store
        )
        self.app = create_agent_app(
            pipeline=self.pipeline,
            allowed_origins=["http://localhost:8080", "http://127.0.0.1:8080"],
            agent_token="SecretAgentToken999"
        )
        self.client = self.app.test_client()
        self.headers = {
            "Origin": "http://localhost:8080",
            "X-Agent-Token": "SecretAgentToken999",
            "Content-Type": "application/json"
        }
        self.synthetic_samples = generate_synthetic_samples(15, jitter=0.002, seed=42)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_health_endpoint(self):
        """Verifies GET /local/health returns 200 OK and service status."""
        resp = self.client.get("/local/health", headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["bound_host"], "127.0.0.1")

    def test_enroll_endpoint_success(self):
        """Verifies POST /local/enroll registers user and returns public key."""
        payload = {
            "user_id": "api_user_1",
            "samples": self.synthetic_samples,
            "feature_names": CORE_BEHAVIOURAL_FEATURES,
            "recovery_key": "MyRecoveryPassword1!"
        }
        resp = self.client.post("/local/enroll", json=payload, headers=self.headers)
        self.assertEqual(resp.status_code, 201)
        data = resp.get_json()
        self.assertEqual(data["status"], "success")
        self.assertIn("public_key_hex", data)
        self.assertIn("baseline_summary", data)
        self.assertNotIn("private_key", data)

    def test_verify_and_generate_proof_flow(self):
        """Verifies end-to-end /local/verify -> /local/generate-proof workflow."""
        # 1. Enroll
        enroll_payload = {
            "user_id": "api_flow_user",
            "samples": self.synthetic_samples,
            "feature_names": CORE_BEHAVIOURAL_FEATURES
        }
        enr_resp = self.client.post("/local/enroll", json=enroll_payload, headers=self.headers)
        self.assertEqual(enr_resp.status_code, 201)

        # 2. Verify typing
        verify_payload = {
            "user_id": "api_flow_user",
            "features": self.synthetic_samples[0]["features"]
        }
        ver_resp = self.client.post("/local/verify", json=verify_payload, headers=self.headers)
        self.assertEqual(ver_resp.status_code, 200)
        ver_data = ver_resp.get_json()
        self.assertEqual(ver_data["decision"], "GENUINE")
        auth_ticket = ver_data.get("auth_ticket")
        self.assertIsNotNone(auth_ticket)

        # 3. Generate Proof with ticket
        proof_payload = {
            "user_id": "api_flow_user",
            "server_nonce": "test_server_nonce_hex",
            "session_id": "api_session_1",
            "auth_ticket": auth_ticket
        }
        proof_resp = self.client.post("/local/generate-proof", json=proof_payload, headers=self.headers)
        self.assertEqual(proof_resp.status_code, 200)
        proof_data = proof_resp.get_json()
        self.assertEqual(proof_data["status"], "success")
        self.assertIn("commitment_R_hex", proof_data["proof"])
        self.assertIn("response_s_hex", proof_data["proof"])

        # 4. Attempt proof with burned ticket fails (403 Forbidden)
        proof_resp_replayed = self.client.post("/local/generate-proof", json=proof_payload, headers=self.headers)
        self.assertEqual(proof_resp_replayed.status_code, 403)

    def test_generate_proof_without_ticket_fails_403(self):
        """Verifies proof generation without auth_ticket returns HTTP 403 Forbidden."""
        payload = {
            "user_id": "api_flow_user",
            "server_nonce": "nonce_xyz",
            "session_id": "sess_xyz",
            "auth_ticket": ""
        }
        resp = self.client.post("/local/generate-proof", json=payload, headers=self.headers)
        self.assertEqual(resp.status_code, 403)

    def test_profile_status_endpoint(self):
        """Verifies GET /local/profile-status returns profile stats."""
        # Enroll user
        self.pipeline.enroll_user("status_user", self.synthetic_samples)

        resp = self.client.get("/local/profile-status?user_id=status_user", headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["user_id"], "status_user")
        self.assertIn("baseline_profile", data)
        self.assertIn("adaptive_profile", data)


class TestAgentAPISecurityAndPrivacy(unittest.TestCase):
    """Tests security boundaries: unauthorized origins, tokens, privacy compliance, and loopback."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

        self.key_store = SecureKeyStore(storage_dir=self.base_path / "keystore", use_dpapi=True)
        self.pipeline = LocalAuthPipeline(
            models_root=self.base_path / "models",
            profiles_root=self.base_path / "profiles",
            key_store=self.key_store
        )
        self.app = create_agent_app(
            pipeline=self.pipeline,
            allowed_origins=["http://localhost:8080", "http://127.0.0.1:8080"],
            agent_token="ExpectedAgentToken"
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_unauthorized_browser_origin_rejected_403(self):
        """CRITICAL: Requests from unauthorized web origins are blocked with HTTP 403."""
        headers = {
            "Origin": "http://malicious-phishing-site.com",
            "X-Agent-Token": "ExpectedAgentToken",
            "Content-Type": "application/json"
        }
        resp = self.client.get("/local/health", headers=headers)
        self.assertEqual(resp.status_code, 403)
        data = resp.get_json()
        self.assertIn("Origin 'http://malicious-phishing-site.com' is not authorized", data["message"])

    def test_missing_or_invalid_agent_token_rejected_401(self):
        """Verifies invalid or missing X-Agent-Token returns HTTP 401."""
        # Missing token
        headers_no_tok = {
            "Origin": "http://localhost:8080",
            "Content-Type": "application/json"
        }
        resp = self.client.get("/local/health", headers=headers_no_tok)
        self.assertEqual(resp.status_code, 401)

        # Invalid token
        headers_bad_tok = {
            "Origin": "http://localhost:8080",
            "X-Agent-Token": "WrongToken123",
            "Content-Type": "application/json"
        }
        resp2 = self.client.get("/local/health", headers=headers_bad_tok)
        self.assertEqual(resp2.status_code, 401)

    def test_privacy_enforcement_blocks_passwords_and_raw_text(self):
        """CRITICAL: Rejects payloads containing passwords, typed_text, or raw keystrokes."""
        headers = {
            "Origin": "http://localhost:8080",
            "X-Agent-Token": "ExpectedAgentToken",
            "Content-Type": "application/json"
        }
        leaky_payload = {
            "user_id": "alice",
            "password": "SecretPassword123!",
            "features": {"mean_dwell_time": 0.12}
        }
        resp = self.client.post("/local/verify", json=leaky_payload, headers=headers)
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertIn("Privacy Policy Violation", data["message"])

    def test_privacy_enforcement_blocks_typed_text(self):
        """CRITICAL: Rejects payloads attempting to transmit actual typed characters."""
        headers = {
            "Origin": "http://localhost:8080",
            "X-Agent-Token": "ExpectedAgentToken",
            "Content-Type": "application/json"
        }
        leaky_payload = {
            "user_id": "alice",
            "typed_text": "I love machine learning",
            "features": {"mean_dwell_time": 0.12}
        }
        resp = self.client.post("/local/verify", json=leaky_payload, headers=headers)
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertIn("Privacy Policy Violation", data["message"])

    def test_preflight_cors_options_handling(self):
        """Verifies browser CORS preflight OPTIONS requests return 200 with proper headers."""
        headers = {
            "Origin": "http://localhost:8080",
            "Access-Control-Request-Method": "POST"
        }
        resp = self.client.open("/local/verify", method="OPTIONS", headers=headers)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "http://localhost:8080")


if __name__ == "__main__":
    unittest.main()
