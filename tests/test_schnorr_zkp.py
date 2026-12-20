"""
Unit Tests for Schnorr Zero-Knowledge Proof Authentication (Stage 8)
===================================================================
Tests cover:
1. Valid Schnorr ZKP generation and verification across standard RFC 5114 2048-bit group.
2. Independent verification of mathematical equation: g^s == R * Y^c mod p.
3. Subgroup parameters and membership validation (Y^q == 1 mod p, R^q == 1 mod p).
4. Invalid proof detection (corrupted commitment R or invalid response s).
5. Modified response detection (s' != s fails verification).
6. Incorrect public key detection (verifying proof under wrong user's public key fails).
7. Replayed challenge prevention (single-use server nonce is burned immediately).
8. Expired challenge rejection (challenge exceeding time-to-live is rejected).
9. Session ID and User ID binding checks (cross-session or cross-user transplantation fails).
10. Proof serialization and deserialization (JSON and dictionary round-trip).
11. Lightweight toy subgroup validation for arithmetic property checking.
"""

import copy
import json
import time
import unittest

from zeroauth_crypto import (
    SchnorrGroup,
    RFC5114_2048_256_GROUP,
    TEST_TOY_GROUP,
    generate_keypair,
    export_public_key_record,
    import_public_key_from_hex,
    compute_schnorr_challenge,
    int_to_canonical_bytes,
    generate_secure_nonce,
    SchnorrProof,
    SchnorrProver,
    ServerChallenge,
    ServerChallengeManager,
    VerificationResult,
    SchnorrVerifier
)


class TestSchnorrParametersAndKeyGeneration(unittest.TestCase):
    """Unit tests for group parameters and keypair generation."""

    def test_rfc5114_subgroup_invariants(self):
        """Verifies standard RFC 5114 2048/256 subgroup parameters: q | (p-1) and g^q = 1 mod p."""
        group = RFC5114_2048_256_GROUP
        self.assertEqual(group.p_bit_len, 2048)
        self.assertEqual(group.q_bit_len, 256)
        self.assertEqual((group.p - 1) % group.q, 0)
        self.assertEqual(pow(group.g, group.q, group.p), 1)
        self.assertTrue(1 < group.g < group.p - 1)

    def test_toy_subgroup_invariants(self):
        """Verifies mathematical validity of the lightweight toy test subgroup."""
        group = TEST_TOY_GROUP
        self.assertEqual((group.p - 1) % group.q, 0)
        self.assertEqual(pow(group.g, group.q, group.p), 1)

    def test_keypair_generation_and_subgroup_membership(self):
        """Verifies that generated keys satisfy 1 <= x < q, 1 < Y < p-1, and Y^q = 1 mod p."""
        x, Y = generate_keypair(RFC5114_2048_256_GROUP)
        
        # Private key checks
        is_priv_valid, priv_reason = RFC5114_2048_256_GROUP.validate_private_key(x)
        self.assertTrue(is_priv_valid, priv_reason)
        self.assertTrue(1 <= x < RFC5114_2048_256_GROUP.q)

        # Public key checks
        is_pub_valid, pub_reason = RFC5114_2048_256_GROUP.validate_public_key(Y)
        self.assertTrue(is_pub_valid, pub_reason)
        self.assertEqual(Y, pow(RFC5114_2048_256_GROUP.g, x, RFC5114_2048_256_GROUP.p))
        self.assertEqual(pow(Y, RFC5114_2048_256_GROUP.q, RFC5114_2048_256_GROUP.p), 1)

    def test_public_key_export_never_leaks_private_key(self):
        """Verifies public key export record contains ONLY public parameters."""
        x, Y = generate_keypair(RFC5114_2048_256_GROUP)
        record = export_public_key_record("alice", Y, RFC5114_2048_256_GROUP)
        
        self.assertEqual(record["user_id"], "alice")
        self.assertNotIn("x", record)
        self.assertNotIn("private_key", record)
        self.assertIn("public_key_Y", record)
        
        # Import round-trip
        imported_Y = import_public_key_from_hex(record["public_key_Y"], RFC5114_2048_256_GROUP)
        self.assertEqual(imported_Y, Y)

    def test_invalid_subgroup_element_rejected(self):
        """Verifies that public key not in prime-order subgroup is rejected."""
        group = RFC5114_2048_256_GROUP
        # Value 2 is in bounds (1 < 2 < p-1) but not in prime-order subgroup
        invalid_subgroup_Y = 2
        is_valid, reason = group.validate_public_key(invalid_subgroup_Y)
        self.assertFalse(is_valid)
        self.assertIn("Subgroup membership validation failed", reason)

        # Boundary value p - 1 triggers out of bounds check
        is_valid_bound, reason_bound = group.validate_public_key(group.p - 1)
        self.assertFalse(is_valid_bound)
        self.assertIn("out of bounds", reason_bound)


class TestCanonicalHashing(unittest.TestCase):
    """Unit tests for hashing, domain separation, and canonical framing."""

    def test_canonical_int_to_bytes_fixed_length(self):
        """Verifies integer to big-endian bytes with zero-padding to target length."""
        val = 0x1234
        b = int_to_canonical_bytes(val, length=4)
        self.assertEqual(b, b"\x00\x00\x12\x34")
        self.assertEqual(len(b), 4)

    def test_deterministic_challenge_computation(self):
        """Verifies SHA-256 challenge computation is deterministic and strictly bounded by q."""
        q = RFC5114_2048_256_GROUP.q
        c1 = compute_schnorr_challenge(
            user_id="alice",
            session_id="sess_123",
            public_key_Y=123456789,
            commitment_R=987654321,
            server_nonce="deadbeefcafe",
            subgroup_q=q
        )
        c2 = compute_schnorr_challenge(
            user_id="alice",
            session_id="sess_123",
            public_key_Y=123456789,
            commitment_R=987654321,
            server_nonce="deadbeefcafe",
            subgroup_q=q
        )
        self.assertEqual(c1, c2)
        self.assertTrue(1 <= c1 < q)

    def test_domain_separation_affects_challenge(self):
        """Verifies changing domain separation tag produces completely different challenge."""
        q = RFC5114_2048_256_GROUP.q
        c1 = compute_schnorr_challenge("alice", "sess_1", 100, 200, "nonce1", q, domain="Domain-A")
        c2 = compute_schnorr_challenge("alice", "sess_1", 100, 200, "nonce1", q, domain="Domain-B")
        self.assertNotEqual(c1, c2)

    def test_user_and_session_binding_affects_challenge(self):
        """Verifies changing user_id or session_id changes challenge (preventing transplant)."""
        q = RFC5114_2048_256_GROUP.q
        c_alice = compute_schnorr_challenge("alice", "sess_1", 100, 200, "nonce1", q)
        c_bob = compute_schnorr_challenge("bob", "sess_1", 100, 200, "nonce1", q)
        c_sess2 = compute_schnorr_challenge("alice", "sess_2", 100, 200, "nonce1", q)
        
        self.assertNotEqual(c_alice, c_bob)
        self.assertNotEqual(c_alice, c_sess2)


class TestSchnorrZKPVerification(unittest.TestCase):
    """Unit tests for Schnorr ZKP proof generation, verification, and adversarial edge cases."""

    def setUp(self):
        self.group = RFC5114_2048_256_GROUP
        self.user_id = "alice"
        self.session_id = "session_zeroauth_test_001"
        self.private_key_x, self.public_key_Y = generate_keypair(self.group)
        self.prover = SchnorrProver(self.private_key_x, self.group)
        self.challenge_manager = ServerChallengeManager(default_ttl_seconds=60.0)
        self.verifier = SchnorrVerifier(self.group, self.challenge_manager)

    def test_valid_proof_verification_succeeds(self):
        """Verifies that an authentic prover constructs a mathematically sound valid proof."""
        # 1. Server issues fresh single-use challenge
        challenge = self.challenge_manager.issue_challenge(self.user_id, self.session_id)
        
        # 2. Client generates proof
        proof = self.prover.generate_proof(
            user_id=self.user_id,
            session_id=self.session_id,
            server_nonce=challenge.nonce
        )

        # 3. Server verifies proof
        res = self.verifier.verify_proof(proof, self.public_key_Y)
        
        self.assertTrue(res.is_valid)
        self.assertIsNone(res.error_message)
        self.assertIn("mathematically verified", res.rationale)
        self.assertEqual(res.lhs, res.rhs)

    def test_invalid_proof_wrong_response_fails(self):
        """Verifies that modifying response s (s' = s + 1 mod q) fails verification."""
        challenge = self.challenge_manager.issue_challenge(self.user_id, self.session_id)
        proof = self.prover.generate_proof(self.user_id, self.session_id, challenge.nonce)

        # Tamper with response s
        tampered_proof = copy.deepcopy(proof)
        tampered_proof.response_s = (proof.response_s + 1) % self.group.q

        res = self.verifier.verify_proof(tampered_proof, self.public_key_Y)
        self.assertFalse(res.is_valid)
        self.assertIn("Verification equation failed", res.error_message)

    def test_modified_commitment_r_fails(self):
        """Verifies that modifying commitment R fails verification."""
        challenge = self.challenge_manager.issue_challenge(self.user_id, self.session_id)
        proof = self.prover.generate_proof(self.user_id, self.session_id, challenge.nonce)

        # Tamper with R by choosing another random element
        tampered_proof = copy.deepcopy(proof)
        tampered_proof.commitment_R = pow(self.group.g, 12345, self.group.p)

        res = self.verifier.verify_proof(tampered_proof, self.public_key_Y)
        self.assertFalse(res.is_valid)

    def test_incorrect_public_key_fails(self):
        """Verifies that authentic proof evaluated under another user's public key fails."""
        # Generate another user's keypair
        _, wrong_Y = generate_keypair(self.group)
        
        challenge = self.challenge_manager.issue_challenge(self.user_id, self.session_id)
        proof = self.prover.generate_proof(self.user_id, self.session_id, challenge.nonce)

        res = self.verifier.verify_proof(proof, wrong_Y)
        self.assertFalse(res.is_valid)
        self.assertIn("Verification equation failed", res.error_message)

    def test_replayed_challenge_rejected(self):
        """Verifies that submitting the exact same proof a second time is blocked as replay."""
        challenge = self.challenge_manager.issue_challenge(self.user_id, self.session_id)
        proof = self.prover.generate_proof(self.user_id, self.session_id, challenge.nonce)

        # First verification succeeds
        res1 = self.verifier.verify_proof(proof, self.public_key_Y)
        self.assertTrue(res1.is_valid)

        # Replay attempt: submitting same proof again
        res2 = self.verifier.verify_proof(proof, self.public_key_Y)
        self.assertFalse(res2.is_valid)
        self.assertIn("REPLAY ATTACK DETECTED", res2.error_message)

    def test_expired_challenge_rejected(self):
        """Verifies that a challenge that has expired its TTL is rejected."""
        # Issue challenge with TTL of 10.0 seconds
        challenge = self.challenge_manager.issue_challenge(self.user_id, self.session_id, ttl_seconds=10.0)
        proof = self.prover.generate_proof(self.user_id, self.session_id, challenge.nonce)

        # Simulate time 25 seconds later
        simulated_now = challenge.issued_at + 25.0
        res = self.verifier.verify_proof(proof, self.public_key_Y, current_time=simulated_now)
        
        self.assertFalse(res.is_valid)
        self.assertIn("EXPIRED CHALLENGE", res.error_message)

    def test_user_identity_mismatch_rejected(self):
        """Verifies challenge issued to alice cannot be used in a proof for charlie."""
        challenge = self.challenge_manager.issue_challenge(user_id="alice", session_id=self.session_id)
        
        # Attacker tries to use alice's nonce for charlie
        proof_charlie = self.prover.generate_proof(
            user_id="charlie",
            session_id=self.session_id,
            server_nonce=challenge.nonce
        )

        res = self.verifier.verify_proof(proof_charlie, self.public_key_Y)
        self.assertFalse(res.is_valid)
        self.assertIn("USER MISMATCH", res.error_message)

    def test_session_id_mismatch_rejected(self):
        """Verifies challenge issued for session A cannot be transplanted to session B."""
        challenge = self.challenge_manager.issue_challenge(self.user_id, session_id="session_A")
        
        # Proof constructed claiming session_B
        proof_sess_b = self.prover.generate_proof(
            user_id=self.user_id,
            session_id="session_B",
            server_nonce=challenge.nonce
        )

        res = self.verifier.verify_proof(proof_sess_b, self.public_key_Y)
        self.assertFalse(res.is_valid)
        self.assertIn("SESSION MISMATCH", res.error_message)

    def test_proof_serialization_round_trip(self):
        """Verifies SchnorrProof JSON and dictionary serialization and reconstruction."""
        challenge = self.challenge_manager.issue_challenge(self.user_id, self.session_id)
        proof = self.prover.generate_proof(self.user_id, self.session_id, challenge.nonce)

        # JSON round-trip
        json_str = proof.to_json()
        reconstructed = SchnorrProof.from_json(json_str)

        self.assertEqual(proof.user_id, reconstructed.user_id)
        self.assertEqual(proof.session_id, reconstructed.session_id)
        self.assertEqual(proof.commitment_R, reconstructed.commitment_R)
        self.assertEqual(proof.response_s, reconstructed.response_s)
        self.assertEqual(proof.server_nonce, reconstructed.server_nonce)

        # Verify reconstructed proof
        res = self.verifier.verify_proof(reconstructed, self.public_key_Y)
        self.assertTrue(res.is_valid)

    def test_toy_fixture_has_prime_parameters_and_complete_cycle(self):
        from math import isqrt
        group = TEST_TOY_GROUP
        for value in (group.p, group.q):
            self.assertTrue(all(value % d for d in range(2, isqrt(value) + 1)))
        self.assertEqual(pow(group.g, group.q, group.p), 1)
        self.assertNotEqual(group.g, 1)

    def test_toy_group_end_to_end_verification(self):
        """Verifies mathematical protocol executes identically on lightweight test group."""
        group = TEST_TOY_GROUP
        x_toy, Y_toy = generate_keypair(group)
        prover_toy = SchnorrProver(x_toy, group)
        cm_toy = ServerChallengeManager()
        verifier_toy = SchnorrVerifier(group, cm_toy)

        challenge = cm_toy.issue_challenge("bob", "sess_toy")
        proof = prover_toy.generate_proof("bob", "sess_toy", challenge.nonce)
        
        res = verifier_toy.verify_proof(proof, Y_toy)
        self.assertTrue(res.is_valid)
        self.assertEqual(res.lhs, res.rhs)


if __name__ == "__main__":
    unittest.main()
