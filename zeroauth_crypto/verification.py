"""
ZeroAuth Cryptography Module: Schnorr ZKP Verification and Challenge Registry (Stage 8)
======================================================================================
Implements server-side verification of Schnorr Zero-Knowledge Proofs,
subgroup validation, single-use challenge registry, replay protection, and session binding.

Verification Invariants:
1. Subgroup Membership:
   - 1 < Y < p - 1 and Y^q mod p == 1 (Public key check)
   - 1 < R < p - 1 and R^q mod p == 1 (Commitment check)
   - 0 <= s < q (Response range check)
2. Challenge Lifecycle:
   - Single-use: Once evaluated, nonces are burned immediately.
   - Expiration: Expired challenges are rejected (configurable TTL).
   - Binding: Binds proof strictly to designated user_id and session_id.
3. Mathematical Equation:
   g^s mod p == (R * Y^c) mod p

Implementation Notes & Security Limitations:
- Group: RFC 5114 Section 2.3 (2048-bit MODP with 256-bit prime subgroup).
- Big-integer exponentiation pow(base, exp, mod) is evaluated in CPython C core.
- Server-side verification is zero-knowledge: The verifier holds ONLY public parameters
  (g, p, q, Y, R, s, c) and never learns or processes private key x.
- Side-Channel Context: Because the verifier operates exclusively on public data,
  verifier-side execution does not leak secret key material. For client-side prover
  deployments handling secret x in high-adversary hardware environments, constant-time
  arithmetic implementations (e.g. libsodium) should be preferred.
"""

import time
from typing import Dict, List, Optional, Tuple, Any

from zeroauth_crypto.hashing import compute_schnorr_challenge, generate_secure_nonce, DOMAIN_ZEROAUTH_SCHNORR_V1
from zeroauth_crypto.key_generation import SchnorrGroup, get_default_group
from zeroauth_crypto.schnorr import SchnorrProof


class ServerChallenge:
    """Represents a stateful cryptographic challenge issued by the server."""

    def __init__(
        self,
        nonce: str,
        user_id: str,
        session_id: str,
        ttl_seconds: float = 60.0,
        issued_at: Optional[float] = None
    ):
        self.nonce = nonce
        self.user_id = user_id
        self.session_id = session_id
        self.ttl_seconds = float(ttl_seconds)
        self.issued_at = issued_at if issued_at is not None else time.time()
        self.is_consumed = False

    def is_expired(self, current_time: Optional[float] = None) -> bool:
        """Checks if challenge has exceeded its time-to-live."""
        now = current_time if current_time is not None else time.time()
        return (now - self.issued_at) > self.ttl_seconds


class ServerChallengeManager:
    """
    Manages issuance, single-use consumption, expiry, and binding of server challenge nonces.
    Prevents replay attacks, proof recycling, and cross-session transplantation.
    """

    def __init__(self, default_ttl_seconds: float = 60.0):
        self.default_ttl = float(default_ttl_seconds)
        # In-memory challenge store: nonce -> ServerChallenge
        self._challenges: Dict[str, ServerChallenge] = {}

    def issue_challenge(
        self,
        user_id: str,
        session_id: str,
        ttl_seconds: Optional[float] = None
    ) -> ServerChallenge:
        """
        Issues a fresh, cryptographically random challenge nonce bound to user and session.
        """
        if not user_id:
            raise ValueError("user_id is required to issue challenge.")
        if not session_id:
            raise ValueError("session_id is required to issue challenge.")

        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
        nonce = generate_secure_nonce(32)

        challenge = ServerChallenge(
            nonce=nonce,
            user_id=user_id,
            session_id=session_id,
            ttl_seconds=ttl
        )
        self._challenges[nonce] = challenge
        return challenge

    def validate_and_consume_challenge(
        self,
        nonce: str,
        user_id: str,
        session_id: str,
        current_time: Optional[float] = None
    ) -> Tuple[bool, str]:
        """
        Validates that a challenge nonce is authentic, unconsumed, not expired,
        and bound to the matching user and session. Immediately marks it consumed.
        """
        challenge = self._challenges.get(nonce)
        if challenge is None:
            return False, "Challenge nonce not found or invalid."

        # Check for replay attack
        if challenge.is_consumed:
            return False, "REPLAY ATTACK DETECTED: Challenge nonce has already been consumed (single-use violation)."

        # Mark consumed immediately to burn single-use nonce
        challenge.is_consumed = True

        # Check for TTL expiration
        if challenge.is_expired(current_time=current_time):
            age = (current_time or time.time()) - challenge.issued_at
            return False, f"EXPIRED CHALLENGE: Challenge expired ({age:.1f}s old, TTL {challenge.ttl_seconds:.1f}s)."

        # Check user identity binding
        if challenge.user_id != user_id:
            return False, f"USER MISMATCH: Challenge was issued to '{challenge.user_id}', but presented for '{user_id}'."

        # Check session binding
        if challenge.session_id != session_id:
            return False, f"SESSION MISMATCH: Challenge belongs to session '{challenge.session_id}', not '{session_id}'."

        return True, "Challenge successfully validated and consumed."

    def purge_expired(self, current_time: Optional[float] = None):
        """Purges old expired challenges to free memory."""
        now = current_time if current_time is not None else time.time()
        self._challenges = {
            nonce: ch for nonce, ch in self._challenges.items()
            if not ch.is_expired(now) or (now - ch.issued_at < ch.ttl_seconds * 2)
        }


class VerificationResult:
    """Encapsulates the result of a Schnorr Zero-Knowledge Proof verification."""

    def __init__(
        self,
        is_valid: bool,
        user_id: str,
        session_id: str,
        error_message: Optional[str] = None,
        rationale: Optional[str] = None,
        challenge_c: Optional[int] = None,
        lhs: Optional[int] = None,
        rhs: Optional[int] = None
    ):
        self.is_valid = is_valid
        self.user_id = user_id
        self.session_id = session_id
        self.error_message = error_message
        self.rationale = rationale
        self.challenge_c = challenge_c
        self.lhs = lhs
        self.rhs = rhs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "error_message": self.error_message,
            "rationale": self.rationale,
            "challenge_c": hex(self.challenge_c)[2:] if self.challenge_c is not None else None
        }


class SchnorrVerifier:
    """
    Server-side verifier for Schnorr Zero-Knowledge Proofs.
    Possesses only public keys Y; has ZERO knowledge of private keys.
    """

    def __init__(
        self,
        group: Optional[SchnorrGroup] = None,
        challenge_manager: Optional[ServerChallengeManager] = None
    ):
        self.group = group or get_default_group()
        self.challenge_manager = challenge_manager or ServerChallengeManager()

    def verify_proof(
        self,
        proof: SchnorrProof,
        public_key_Y: int,
        enforce_challenge_registry: bool = True,
        current_time: Optional[float] = None
    ) -> VerificationResult:
        """
        Verifies a Schnorr Zero-Knowledge Proof of Knowledge.

        Verification Steps:
        1. Public Key Subgroup Validation: 1 < Y < p - 1 and Y^q mod p == 1.
        2. Proof Commitment Validation: 1 < R < p - 1 and R^q mod p == 1.
        3. Response Range Validation: 0 <= s < q.
        4. Challenge Registry Validation (Single-use, expiry, session/user binding).
        5. Recompute Fiat-Shamir challenge c = SHA256(domain || user || session || Y || R || nonce) mod q.
        6. Compute LHS = g^s mod p.
        7. Compute RHS = (R * Y^c) mod p.
        8. Assert LHS == RHS.

        Args:
            proof: SchnorrProof instance submitted by client.
            public_key_Y: Registered public key of the authenticating user.
            enforce_challenge_registry: Whether to enforce single-use server nonce registry.
            current_time: Optional explicit timestamp for test deterministic time validation.

        Returns:
            VerificationResult instance.
        """
        # 1. Validate Public Key Y
        y_valid, y_reason = self.group.validate_public_key(public_key_Y)
        if not y_valid:
            return VerificationResult(
                is_valid=False,
                user_id=proof.user_id,
                session_id=proof.session_id,
                error_message=f"Invalid public key: {y_reason}"
            )

        # 2. Validate Commitment R
        if proof.commitment_R <= 1 or proof.commitment_R >= self.group.p - 1:
            return VerificationResult(
                is_valid=False,
                user_id=proof.user_id,
                session_id=proof.session_id,
                error_message=f"Commitment R out of bounds: must satisfy 1 < R < p - 1 (got {proof.commitment_R})."
            )
        if pow(proof.commitment_R, self.group.q, self.group.p) != 1:
            return VerificationResult(
                is_valid=False,
                user_id=proof.user_id,
                session_id=proof.session_id,
                error_message="Commitment R subgroup membership check failed: R^q mod p != 1."
            )

        # 3. Validate Response s range: 0 <= s < q
        if proof.response_s < 0 or proof.response_s >= self.group.q:
            return VerificationResult(
                is_valid=False,
                user_id=proof.user_id,
                session_id=proof.session_id,
                error_message=f"Response s out of range: must satisfy 0 <= s < q (got {proof.response_s})."
            )

        # 4. Enforce Server Challenge Lifecycle (Single-use, TTL, Binding)
        if enforce_challenge_registry:
            ch_valid, ch_reason = self.challenge_manager.validate_and_consume_challenge(
                nonce=proof.server_nonce,
                user_id=proof.user_id,
                session_id=proof.session_id,
                current_time=current_time
            )
            if not ch_valid:
                return VerificationResult(
                    is_valid=False,
                    user_id=proof.user_id,
                    session_id=proof.session_id,
                    error_message=f"Server challenge validation failed: {ch_reason}"
                )

        # 5. Recompute Challenge c
        c = compute_schnorr_challenge(
            user_id=proof.user_id,
            session_id=proof.session_id,
            public_key_Y=public_key_Y,
            commitment_R=proof.commitment_R,
            server_nonce=proof.server_nonce,
            subgroup_q=self.group.q,
            domain=proof.domain,
            p_byte_len=self.group.p_byte_len
        )

        # 6. Compute Verification Equation:
        # LHS = g^s mod p
        lhs = pow(self.group.g, proof.response_s, self.group.p)

        # RHS = (R * Y^c) mod p = (R * (Y^c mod p)) mod p
        y_c = pow(public_key_Y, c, self.group.p)
        rhs = (proof.commitment_R * y_c) % self.group.p

        # 7. Check Equality
        if lhs == rhs:
            return VerificationResult(
                is_valid=True,
                user_id=proof.user_id,
                session_id=proof.session_id,
                rationale="Schnorr Zero-Knowledge Proof mathematically verified (g^s == R * Y^c mod p).",
                challenge_c=c,
                lhs=lhs,
                rhs=rhs
            )
        else:
            return VerificationResult(
                is_valid=False,
                user_id=proof.user_id,
                session_id=proof.session_id,
                error_message="Verification equation failed: g^s mod p != (R * Y^c) mod p. Invalid discrete-log proof.",
                challenge_c=c,
                lhs=lhs,
                rhs=rhs
            )
