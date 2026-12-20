"""
ZeroAuth Cryptography Module: Schnorr Zero-Knowledge Proof Protocol (Stage 8)
============================================================================
Implements the Schnorr non-interactive discrete-logarithm proof of knowledge protocol
with Fiat-Shamir transformation and server challenge nonce binding.

Protocol Flow:
1. Prover (Client) selects fresh CSPRNG randomness r in [1, q - 1].
2. Prover computes commitment R = g^r mod p.
3. Prover obtains fresh server challenge nonce bound to (user_id, session_id).
4. Prover calculates challenge c = SHA256(domain || user || session || Y || R || nonce) mod q.
5. Prover computes response s = (r + c * x) mod q.
6. Prover clears ephemeral randomness r from memory.
7. Prover returns SchnorrProof(R, s, user_id, session_id, server_nonce).

Security Invariants:
- Never transmits the private key x.
- Never reuses commitment randomness r (reusing r across two challenges leaks x = (s1 - s2)/(c1 - c2)).
- Binds proof tightly to user_id, session_id, and single-use server nonce.
- Verifiable by anyone possessing public key Y = g^x mod p without learning x.
"""

import json
import secrets
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple, Any

from zeroauth_crypto.hashing import compute_schnorr_challenge, DOMAIN_ZEROAUTH_SCHNORR_V1
from zeroauth_crypto.key_generation import SchnorrGroup, get_default_group


class SchnorrProof:
    """
    Container for a Schnorr Zero-Knowledge Proof of Knowledge.
    Proves knowledge of discrete logarithm x such that Y = g^x mod p
    without revealing any information about x.
    """

    def __init__(
        self,
        user_id: str,
        session_id: str,
        commitment_R: int,
        response_s: int,
        server_nonce: str,
        domain: str = DOMAIN_ZEROAUTH_SCHNORR_V1,
        timestamp: Optional[str] = None,
        group_name: str = "RFC5114-2048-MODP-256-Subgroup"
    ):
        self.user_id = user_id
        self.session_id = session_id
        self.commitment_R = int(commitment_R)
        self.response_s = int(response_s)
        self.server_nonce = server_nonce
        self.domain = domain
        self.timestamp = timestamp or datetime.now(timezone.utc).isoformat()
        self.group_name = group_name

    def to_dict(self) -> Dict[str, Any]:
        """Serializes proof into a canonical JSON-compatible dictionary."""
        return {
            "user_id": self.user_id,
            "session_id": self.session_id,
            "commitment_R_hex": hex(self.commitment_R)[2:],
            "commitment_R": self.commitment_R,
            "response_s_hex": hex(self.response_s)[2:],
            "response_s": self.response_s,
            "server_nonce": self.server_nonce,
            "domain": self.domain,
            "timestamp": self.timestamp,
            "group_name": self.group_name
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SchnorrProof":
        """Reconstructs proof from dictionary."""
        commitment_R = data.get("commitment_R")
        if commitment_R is None and "commitment_R_hex" in data:
            commitment_R = int(data["commitment_R_hex"], 16)

        response_s = data.get("response_s")
        if response_s is None and "response_s_hex" in data:
            response_s = int(data["response_s_hex"], 16)

        return cls(
            user_id=data["user_id"],
            session_id=data["session_id"],
            commitment_R=int(commitment_R),
            response_s=int(response_s),
            server_nonce=data["server_nonce"],
            domain=data.get("domain", DOMAIN_ZEROAUTH_SCHNORR_V1),
            timestamp=data.get("timestamp"),
            group_name=data.get("group_name", "RFC5114-2048-MODP-256-Subgroup")
        )

    def to_json(self) -> str:
        """Converts proof to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "SchnorrProof":
        """Parses proof from JSON string."""
        return cls.from_dict(json.loads(json_str))


class SchnorrProver:
    """
    Client-side prover that constructs zero-knowledge proofs of private key possession.
    Operates strictly within the local client agent; never exposes private key x.
    """

    def __init__(self, private_key_x: int, group: Optional[SchnorrGroup] = None):
        """
        Args:
            private_key_x: Secret integer x in [1, q - 1].
            group: Cryptographic subgroup parameters (RFC 5114 default).
        """
        self.group = group or get_default_group()
        is_valid, reason = self.group.validate_private_key(private_key_x)
        if not is_valid:
            raise ValueError(f"Invalid private key: {reason}")
        
        self._private_key_x = private_key_x
        # Public key Y = g^x mod p
        self.public_key_Y = pow(self.group.g, self._private_key_x, self.group.p)

    def generate_proof(
        self,
        user_id: str,
        session_id: str,
        server_nonce: str,
        domain: str = DOMAIN_ZEROAUTH_SCHNORR_V1
    ) -> SchnorrProof:
        """
        Generates a non-interactive Schnorr Zero-Knowledge Proof bound to the server nonce.

        Step 1: Fresh ephemeral randomness r in [1, q - 1].
                CRITICAL: r must NEVER be reused.
        Step 2: Commitment R = g^r mod p.
        Step 3: Fiat-Shamir challenge c = H(domain || user || session || Y || R || nonce) mod q.
        Step 4: Response s = (r + c * x) mod q.

        Args:
            user_id: Identity of the authenticating user.
            session_id: Active login session identifier.
            server_nonce: Fresh, single-use cryptographic challenge nonce issued by server.
            domain: Domain separation identifier.

        Returns:
            SchnorrProof instance containing (R, s, user_id, session_id, server_nonce).
        """
        if not server_nonce:
            raise ValueError("Server nonce is required to generate proof.")

        # Step 1: Generate fresh ephemeral randomness r uniformly at random in [1, q - 1]
        r = 1 + secrets.randbelow(self.group.q - 1)

        try:
            # Step 2: Calculate commitment R = g^r mod p
            R = pow(self.group.g, r, self.group.p)

            # Step 3: Compute challenge c using canonical SHA-256 hashing
            c = compute_schnorr_challenge(
                user_id=user_id,
                session_id=session_id,
                public_key_Y=self.public_key_Y,
                commitment_R=R,
                server_nonce=server_nonce,
                subgroup_q=self.group.q,
                domain=domain,
                p_byte_len=self.group.p_byte_len
            )

            # Step 4: Calculate response s = (r + c * x) mod q
            s = (r + c * self._private_key_x) % self.group.q

            # Step 5: Construct proof
            proof = SchnorrProof(
                user_id=user_id,
                session_id=session_id,
                commitment_R=R,
                response_s=s,
                server_nonce=server_nonce,
                domain=domain,
                group_name=self.group.name
            )
            return proof

        finally:
            # Ephemeral randomness hygiene: wipe local r
            del r
