"""
ZeroAuth Cryptography Package: Schnorr Zero-Knowledge Proof Authentication
=========================================================================
Exports key generation, Schnorr discrete-log prover, challenge manager,
and zero-knowledge proof verifier.
"""

from zeroauth_crypto.key_generation import (
    SchnorrGroup,
    RFC5114_2048_256_GROUP,
    TEST_TOY_GROUP,
    get_default_group,
    generate_keypair,
    export_public_key_record,
    import_public_key_from_hex
)
from zeroauth_crypto.hashing import (
    DOMAIN_ZEROAUTH_SCHNORR_V1,
    int_to_canonical_bytes,
    canonical_bytes_to_int,
    generate_secure_nonce,
    compute_schnorr_challenge
)
from zeroauth_crypto.schnorr import (
    SchnorrProof,
    SchnorrProver
)
from zeroauth_crypto.verification import (
    ServerChallenge,
    ServerChallengeManager,
    VerificationResult,
    SchnorrVerifier
)

__all__ = [
    "SchnorrGroup",
    "RFC5114_2048_256_GROUP",
    "TEST_TOY_GROUP",
    "get_default_group",
    "generate_keypair",
    "export_public_key_record",
    "import_public_key_from_hex",
    "DOMAIN_ZEROAUTH_SCHNORR_V1",
    "int_to_canonical_bytes",
    "canonical_bytes_to_int",
    "generate_secure_nonce",
    "compute_schnorr_challenge",
    "SchnorrProof",
    "SchnorrProver",
    "ServerChallenge",
    "ServerChallengeManager",
    "VerificationResult",
    "SchnorrVerifier"
]
