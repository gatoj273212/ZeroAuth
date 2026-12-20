"""
Unit & Integration Tests for ZeroAuth Flask Backend & SQLite Database (Stage 9)
==============================================================================
Tests cover:
1. Database initialization, constraints, and audit logging.
2. User Registration (POST /api/register): valid keys, duplicates, validation, privacy checks.
3. Challenge Issuance (POST /api/challenge): fresh nonces, expiration, user binding.
4. Authentication (POST /api/authenticate): Schnorr ZKP verification, session creation, secure cookies.
5. Replay Attack Defense: Single-use challenge consumption rejects replayed nonces.
6. Challenge Expiration Defense: Expired challenges are rejected.
7. Proof Tampering Defense: Corrupted response s or commitment R fails.
8. User & Session Binding Defense: Cross-user challenge theft is blocked.
9. Protected Dashboard (GET /api/dashboard): Active session access, unauthorized rejection.
10. Logout (POST /api/logout): Session revocation and cookie clearance.
11. Privacy Boundary Enforcement: Rejects any payload containing raw keystrokes or private keys.
12. Security Headers & Rate Limiting.
"""

import copy
import json
import time
import unittest
from datetime import datetime, timezone, timedelta

from backend.app import create_app
from backend.database import DatabaseManager
from backend.session_manager import SESSION_COOKIE_NAME
from zeroauth_crypto import (
    RFC5114_2048_256_GROUP,
    TEST_TOY_GROUP,
    generate_keypair,
    SchnorrProver
)


class TestBackendEndpoints(unittest.TestCase):
    """Integration test suite for ZeroAuth Flask REST endpoints and SQLite database."""

    def setUp(self):
        # Use in-memory SQLite database for rapid, isolated testing
        self.app = create_app(
            test_config={
                "TESTING": True,
                "DATABASE_PATH": ":memory:",
                "SECRET_KEY": "test-secret-key-zeroauth"
            },
            group=RFC5114_2048_256_GROUP
        )
        self.client = self.app.test_client()

        # Generate cryptographic keypair for test user 'alice'
        self.priv_x, self.pub_Y = generate_keypair(RFC5114_2048_256_GROUP)
        self.pub_Y_hex = hex(self.pub_Y)[2:]
        self.prover = SchnorrProver(self.priv_x, RFC5114_2048_256_GROUP)

    # -------------------------------------------------------------
    # 1. Registration Endpoint Tests
    # -------------------------------------------------------------
    def test_register_valid_user(self):
        """Verifies successful user registration with valid Schnorr public key."""
        payload = {
            "username": "alice",
            "email": "alice@example.com",
            "public_key": self.pub_Y_hex
        }
        res = self.client.post("/api/register", json=payload)
        self.assertEqual(res.status_code, 201)
        data = res.get_json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["user"]["username"], "alice")
        self.assertEqual(data["user"]["email"], "alice@example.com")

    def test_register_duplicate_username_rejected(self):
        """Verifies that duplicate username registration is rejected with HTTP 409."""
        payload = {
            "username": "alice",
            "email": "alice1@example.com",
            "public_key": self.pub_Y_hex
        }
        self.client.post("/api/register", json=payload)

        # Second attempt with same username
        payload2 = {
            "username": "alice",
            "email": "alice2@example.com",
            "public_key": self.pub_Y_hex
        }
        res2 = self.client.post("/api/register", json=payload2)
        self.assertEqual(res2.status_code, 409)
        data2 = res2.get_json()
        self.assertIn("already registered", data2["message"])

    def test_register_duplicate_email_rejected(self):
        """Verifies that duplicate email registration is rejected with HTTP 409."""
        payload = {
            "username": "user1",
            "email": "shared@example.com",
            "public_key": self.pub_Y_hex
        }
        self.client.post("/api/register", json=payload)

        payload2 = {
            "username": "user2",
            "email": "shared@example.com",
            "public_key": self.pub_Y_hex
        }
        res2 = self.client.post("/api/register", json=payload2)
        self.assertEqual(res2.status_code, 409)

    def test_register_invalid_public_key_rejected(self):
        """Verifies that non-subgroup public key is rejected with HTTP 400."""
        # Value 2 is not in the prime-order subgroup
        payload = {
            "username": "mallory",
            "email": "mallory@example.com",
            "public_key": "2"
        }
        res = self.client.post("/api/register", json=payload)
        self.assertEqual(res.status_code, 400)
        data = res.get_json()
        self.assertIn("Cryptographic public key validation failed", data["message"])

    def test_register_invalid_username_or_email_rejected(self):
        """Verifies validation on malformed username or email."""
        # Username too short
        res1 = self.client.post("/api/register", json={"username": "ab", "email": "a@b.com", "public_key": self.pub_Y_hex})
        self.assertEqual(res1.status_code, 400)

        # Invalid email
        res2 = self.client.post("/api/register", json={"username": "valid_user", "email": "invalid-email", "public_key": self.pub_Y_hex})
        self.assertEqual(res2.status_code, 400)

    def test_privacy_boundary_rejects_biometric_fields(self):
        """CRITICAL: Verifies backend immediately rejects payloads with raw keystrokes or private keys."""
        payload = {
            "username": "alice",
            "email": "alice@example.com",
            "public_key": self.pub_Y_hex,
            "mean_dwell_time": 0.085 # FORBIDDEN BIOMETRIC DATA!
        }
        res = self.client.post("/api/register", json=payload)
        self.assertEqual(res.status_code, 400)
        data = res.get_json()
        self.assertIn("PRIVACY VIOLATION", data["message"])

    # -------------------------------------------------------------
    # 2. Challenge Issuance Tests
    # -------------------------------------------------------------
    def test_issue_challenge_valid_user(self):
        """Verifies that server issues a fresh cryptographic challenge nonce."""
        # Register user first
        self.client.post("/api/register", json={"username": "alice", "email": "alice@example.com", "public_key": self.pub_Y_hex})

        res = self.client.post("/api/challenge", json={"username": "alice"})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "success")
        ch = data["challenge"]
        self.assertIn("challenge_id", ch)
        self.assertIn("nonce", ch)
        self.assertEqual(len(ch["nonce"]), 64) # 32 bytes hex = 64 hex chars
        self.assertEqual(ch["username"], "alice")

    def test_issue_challenge_unknown_user_returns_404(self):
        """Verifies challenge request for non-existent user returns HTTP 404."""
        res = self.client.post("/api/challenge", json={"username": "ghost"})
        self.assertEqual(res.status_code, 404)

    def test_consecutive_challenges_have_fresh_nonces(self):
        """Verifies every issued challenge has a distinct cryptographic nonce."""
        self.client.post("/api/register", json={"username": "alice", "email": "alice@example.com", "public_key": self.pub_Y_hex})
        
        ch1 = self.client.post("/api/challenge", json={"username": "alice"}).get_json()["challenge"]
        ch2 = self.client.post("/api/challenge", json={"username": "alice"}).get_json()["challenge"]
        
        self.assertNotEqual(ch1["challenge_id"], ch2["challenge_id"])
        self.assertNotEqual(ch1["nonce"], ch2["nonce"])

    # -------------------------------------------------------------
    # 3. Authentication (Schnorr ZKP) Tests
    # -------------------------------------------------------------
    def test_authenticate_success_with_valid_schnorr_proof(self):
        """Verifies successful authentication using authentic Schnorr ZKP proof."""
        # 1. Register
        self.client.post("/api/register", json={"username": "alice", "email": "alice@example.com", "public_key": self.pub_Y_hex})

        # 2. Obtain fresh challenge
        ch = self.client.post("/api/challenge", json={"username": "alice"}).get_json()["challenge"]
        
        # 3. Client constructs Schnorr ZKP
        proof = self.prover.generate_proof(
            user_id="alice",
            session_id=ch["challenge_id"],
            server_nonce=ch["nonce"]
        )

        # 4. Submit proof to /api/authenticate
        auth_payload = {
            "username": "alice",
            "challenge_id": ch["challenge_id"],
            "commitment_R": hex(proof.commitment_R)[2:],
            "response_s": hex(proof.response_s)[2:],
            "session_id": ch["challenge_id"]
        }
        res = self.client.post("/api/authenticate", json=auth_payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "success")
        self.assertIn("session_token", data)

        # Verify secure HTTP-Only cookie was set
        cookies = res.headers.getlist("Set-Cookie")
        cookie_header = "; ".join(cookies)
        self.assertIn(SESSION_COOKIE_NAME, cookie_header)
        self.assertIn("HttpOnly", cookie_header)
        self.assertIn("SameSite=Strict", cookie_header)

    def test_replay_attack_rejected(self):
        """Verifies that submitting the exact same proof a second time is blocked as replay."""
        self.client.post("/api/register", json={"username": "alice", "email": "alice@example.com", "public_key": self.pub_Y_hex})
        ch = self.client.post("/api/challenge", json={"username": "alice"}).get_json()["challenge"]
        proof = self.prover.generate_proof("alice", ch["challenge_id"], ch["nonce"])

        auth_payload = {
            "username": "alice",
            "challenge_id": ch["challenge_id"],
            "commitment_R": hex(proof.commitment_R)[2:],
            "response_s": hex(proof.response_s)[2:],
            "session_id": ch["challenge_id"]
        }

        # First attempt: succeeds
        res1 = self.client.post("/api/authenticate", json=auth_payload)
        self.assertEqual(res1.status_code, 200)

        # Second attempt (replay attack): must fail
        res2 = self.client.post("/api/authenticate", json=auth_payload)
        self.assertEqual(res2.status_code, 401)
        data2 = res2.get_json()
        self.assertIn("REPLAY ATTACK DETECTED", data2["message"])

    def test_expired_challenge_rejected(self):
        """Verifies that a challenge submitted after expiration is rejected."""
        self.client.post("/api/register", json={"username": "alice", "email": "alice@example.com", "public_key": self.pub_Y_hex})
        ch = self.client.post("/api/challenge", json={"username": "alice"}).get_json()["challenge"]
        proof = self.prover.generate_proof("alice", ch["challenge_id"], ch["nonce"])

        # Manually alter challenge expiration in DB to simulate past expiration
        db = self.app.config["DB_MANAGER"]
        past_time = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        with db.get_connection() as conn:
            conn.execute("UPDATE challenges SET expires_at = ? WHERE id = ?", (past_time, ch["challenge_id"]))

        auth_payload = {
            "username": "alice",
            "challenge_id": ch["challenge_id"],
            "commitment_R": hex(proof.commitment_R)[2:],
            "response_s": hex(proof.response_s)[2:],
            "session_id": ch["challenge_id"]
        }
        res = self.client.post("/api/authenticate", json=auth_payload)
        self.assertEqual(res.status_code, 401)
        data = res.get_json()
        self.assertIn("EXPIRED CHALLENGE", data["message"])

    def test_tampered_response_rejected(self):
        """Verifies that modifying response s fails mathematical verification."""
        self.client.post("/api/register", json={"username": "alice", "email": "alice@example.com", "public_key": self.pub_Y_hex})
        ch = self.client.post("/api/challenge", json={"username": "alice"}).get_json()["challenge"]
        proof = self.prover.generate_proof("alice", ch["challenge_id"], ch["nonce"])

        # Tampered response s' = s + 1
        tampered_s = (proof.response_s + 1) % RFC5114_2048_256_GROUP.q
        auth_payload = {
            "username": "alice",
            "challenge_id": ch["challenge_id"],
            "commitment_R": hex(proof.commitment_R)[2:],
            "response_s": hex(tampered_s)[2:],
            "session_id": ch["challenge_id"]
        }
        res = self.client.post("/api/authenticate", json=auth_payload)
        self.assertEqual(res.status_code, 401)
        data = res.get_json()
        self.assertIn("verification failed", data["message"])

    def test_challenge_user_mismatch_rejected(self):
        """Verifies challenge issued to alice cannot be authenticated by bob."""
        # Register alice and bob
        self.client.post("/api/register", json={"username": "alice", "email": "alice@example.com", "public_key": self.pub_Y_hex})
        _, bob_Y = generate_keypair(RFC5114_2048_256_GROUP)
        self.client.post("/api/register", json={"username": "bob", "email": "bob@example.com", "public_key": hex(bob_Y)[2:]})

        # Challenge issued to alice
        ch_alice = self.client.post("/api/challenge", json={"username": "alice"}).get_json()["challenge"]
        proof = self.prover.generate_proof("alice", ch_alice["challenge_id"], ch_alice["nonce"])

        # Submitted claiming to be bob
        auth_payload = {
            "username": "bob",
            "challenge_id": ch_alice["challenge_id"],
            "commitment_R": hex(proof.commitment_R)[2:],
            "response_s": hex(proof.response_s)[2:],
            "session_id": ch_alice["challenge_id"]
        }
        res = self.client.post("/api/authenticate", json=auth_payload)
        self.assertEqual(res.status_code, 401)
        data = res.get_json()
        self.assertIn("different user", data["message"])

    # -------------------------------------------------------------
    # 4. Protected Dashboard & Session Management Tests
    # -------------------------------------------------------------
    def test_dashboard_with_authenticated_session(self):
        """Verifies access to protected dashboard with active session."""
        self.client.post("/api/register", json={"username": "alice", "email": "alice@example.com", "public_key": self.pub_Y_hex})
        ch = self.client.post("/api/challenge", json={"username": "alice"}).get_json()["challenge"]
        proof = self.prover.generate_proof("alice", ch["challenge_id"], ch["nonce"])

        auth_payload = {
            "username": "alice",
            "challenge_id": ch["challenge_id"],
            "commitment_R": hex(proof.commitment_R)[2:],
            "response_s": hex(proof.response_s)[2:],
            "session_id": ch["challenge_id"]
        }
        auth_res = self.client.post("/api/authenticate", json=auth_payload)
        session_token = auth_res.get_json()["session_token"]

        # Call GET /api/dashboard with Bearer token
        res = self.client.get("/api/dashboard", headers={"Authorization": f"Bearer {session_token}"})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["user"]["username"], "alice")
        self.assertEqual(data["user"]["email"], "alice@example.com")
        self.assertIn("recent_audit_logs", data)

    def test_dashboard_unauthenticated_rejected(self):
        """Verifies access to dashboard without session returns HTTP 401."""
        res = self.client.get("/api/dashboard")
        self.assertEqual(res.status_code, 401)

    def test_logout_revokes_session(self):
        """Verifies logout revokes session and invalidates subsequent dashboard calls."""
        self.client.post("/api/register", json={"username": "alice", "email": "alice@example.com", "public_key": self.pub_Y_hex})
        ch = self.client.post("/api/challenge", json={"username": "alice"}).get_json()["challenge"]
        proof = self.prover.generate_proof("alice", ch["challenge_id"], ch["nonce"])

        auth_payload = {
            "username": "alice",
            "challenge_id": ch["challenge_id"],
            "commitment_R": hex(proof.commitment_R)[2:],
            "response_s": hex(proof.response_s)[2:],
            "session_id": ch["challenge_id"]
        }
        auth_res = self.client.post("/api/authenticate", json=auth_payload)
        session_token = auth_res.get_json()["session_token"]

        # Logout
        logout_res = self.client.post("/api/logout", headers={"Authorization": f"Bearer {session_token}"})
        self.assertEqual(logout_res.status_code, 200)

        # Subsequent dashboard request must be rejected
        dash_res = self.client.get("/api/dashboard", headers={"Authorization": f"Bearer {session_token}"})
        self.assertEqual(dash_res.status_code, 401)
        data = dash_res.get_json()
        self.assertIn("revoked", data["message"])

    # -------------------------------------------------------------
    # 5. Security Headers & Rate Limiting Tests
    # -------------------------------------------------------------
    def test_security_headers_present_on_response(self):
        """Verifies security headers (X-Content-Type-Options, X-Frame-Options) on responses."""
        res = self.client.get("/api/dashboard")
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")

    def test_rate_limiting_enforcement(self):
        """Verifies that exceeding the 60 requests/minute window returns HTTP 429."""
        # Rapidly fire 65 requests
        for _ in range(60):
            self.client.get("/api/dashboard")
        
        # 61st+ request must be rate limited
        res = self.client.get("/api/dashboard")
        self.assertEqual(res.status_code, 429)
        data = res.get_json()
        self.assertIn("Too many requests", data["message"])

    def test_not_found_returns_clean_json(self):
        """Verifies 404 handler returns clean standardized JSON error."""
        res = self.client.get("/api/nonexistent_endpoint")
        self.assertEqual(res.status_code, 404)
        data = res.get_json()
        self.assertEqual(data["status"], "error")


class TestDatabaseManagerDirect(unittest.TestCase):
    """Direct unit tests for SQLite DatabaseManager operations."""

    def setUp(self):
        self.db = DatabaseManager(db_path=":memory:")

    def test_user_crud(self):
        """Verifies user creation, lookup by id, username, and email."""
        uid = self.db.create_user("charlie", "charlie@example.com", "deadbeef1234")
        self.assertIsInstance(uid, int)

        user_by_id = self.db.get_user_by_id(uid)
        self.assertEqual(user_by_id["username"], "charlie")
        self.assertEqual(user_by_id["email"], "charlie@example.com")

        user_by_name = self.db.get_user_by_username("CHARLIE") # case-insensitive
        self.assertEqual(user_by_name["id"], uid)

        user_by_email = self.db.get_user_by_email("Charlie@Example.com")
        self.assertEqual(user_by_email["id"], uid)

    def test_challenge_crud_and_single_use(self):
        """Verifies challenge insertion, retrieval, and single-use consumption."""
        uid = self.db.create_user("user_ch", "ch@example.com", "aabbcc")
        cid = self.db.create_challenge("ch_001", uid, "nonce_001", "2030-01-01T00:00:00Z")
        self.assertEqual(cid, "ch_001")

        rec = self.db.get_challenge_by_nonce("nonce_001")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["consumed"], 0)

        # Mark consumed first time -> succeeds
        c1 = self.db.mark_challenge_consumed("ch_001")
        self.assertTrue(c1)

        # Mark consumed second time -> fails (already consumed)
        c2 = self.db.mark_challenge_consumed("ch_001")
        self.assertFalse(c2)

    def test_session_crud_and_revocation(self):
        """Verifies session insertion, lookup, and revocation."""
        uid = self.db.create_user("user_sess", "sess@example.com", "112233")
        sid = self.db.create_session("sess_token_123", uid, "2030-01-01T00:00:00Z")
        self.assertEqual(sid, "sess_token_123")

        s_rec = self.db.get_session_by_id("sess_token_123")
        self.assertEqual(s_rec["revoked"], 0)

        # Revoke
        rev1 = self.db.revoke_session("sess_token_123")
        self.assertTrue(rev1)

        rev2 = self.db.revoke_session("sess_token_123")
        self.assertFalse(rev2) # already revoked

    def test_audit_log_recording_and_retrieval(self):
        """Verifies audit event logging and retrieval."""
        uid = self.db.create_user("audit_user", "audit@example.com", "445566")
        self.db.log_event("AUTH_SUCCESS", "SUCCESS", user_id=uid)
        self.db.log_event("LOGOUT", "SUCCESS", user_id=uid)

        logs = self.db.get_user_audit_logs(uid, limit=5)
        self.assertEqual(len(logs), 2)
        # Most recent first
        self.assertEqual(logs[0]["event_type"], "LOGOUT")
        self.assertEqual(logs[1]["event_type"], "AUTH_SUCCESS")


if __name__ == "__main__":
    unittest.main()
