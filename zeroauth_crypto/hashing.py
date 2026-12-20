"""
ZeroAuth Cryptography Module: Canonical Hashing and Domain Separation (Stage 8)
==============================================================================
Implements deterministic, canonical hashing for Schnorr Zero-Knowledge Proofs.
Enforces domain separation, strict type/length framing, and session/user binding
to prevent cross-protocol collision, man-in-the-middle, and replay attacks.

Standards & Conventions:
- SHA-256 cryptographic digest.
- Length-prefixed framing for variable-length strings (RFC canonical format).
- Big-endian fixed-width byte encoding for field elements (modulo p).
- Domain separator string: 'ZeroAuth-Schnorr-ZKP-v1'.
"""

import hashlib
import secrets
from typing import Optional, Union


# Standard protocol domain separation tag
DOMAIN_ZEROAUTH_SCHNORR_V1 = "ZeroAuth-Schnorr-ZKP-v1"


def int_to_canonical_bytes(val: int, length: int) -> bytes:
    """
    Converts a non-negative integer into fixed-length big-endian byte representation.
    
    Args:
        val: Non-negative integer.
        length: Exact byte length (e.g. 256 bytes for 2048-bit prime p).
    """
    if val < 0:
        raise ValueError("Cannot convert negative integer to canonical unsigned bytes.")
    byte_repr = val.to_bytes((val.bit_length() + 7) // 8 or 1, byteorder="big")
    if len(byte_repr) > length:
        raise ValueError(f"Value requires {len(byte_repr)} bytes, exceeding fixed target length {length}.")
    # Left-pad with zeros to match exact fixed width
    return byte_repr.rjust(length, b"\x00")


def canonical_bytes_to_int(b: bytes) -> int:
    """Converts big-endian byte sequence back to integer."""
    return int.from_bytes(b, byteorder="big")


def generate_secure_nonce(num_bytes: int = 32) -> str:
    """
    Generates a cryptographically secure, high-entropy server challenge nonce.
    Uses Python's secrets module (backed by OS CSPRNG / CryptGenRandom).
    """
    return secrets.token_hex(num_bytes)


def compute_schnorr_challenge(
    user_id: str,
    session_id: str,
    public_key_Y: int,
    commitment_R: int,
    server_nonce: str,
    subgroup_q: int,
    domain: str = DOMAIN_ZEROAUTH_SCHNORR_V1,
    p_byte_len: int = 256
) -> int:
    """
    Computes deterministic Fiat-Shamir challenge c using SHA-256 with domain separation.
    
    Hash Framing (Length-prefixed and typed):
    [4-byte len(domain)] || [domain] ||
    [4-byte len(user_id)] || [user_id] ||
    [4-byte len(session_id)] || [session_id] ||
    [p_byte_len bytes public_key_Y] ||
    [p_byte_len bytes commitment_R] ||
    [4-byte len(server_nonce)] || [server_nonce]
    
    Challenge is reduced modulo subgroup prime q:
    c = int(SHA256(canonical_buffer)) mod q
    
    Guarantees:
    - Binds proof strictly to the designated user_id and session_id.
    - Cannot be transplanted to another session, user, or protocol domain.
    """
    if not user_id:
        raise ValueError("user_id cannot be empty for challenge derivation.")
    if not session_id:
        raise ValueError("session_id cannot be empty for challenge derivation.")
    if not server_nonce:
        raise ValueError("server_nonce cannot be empty for challenge derivation.")

    # Canonical byte packing
    domain_b = domain.encode("utf-8")
    user_b = user_id.encode("utf-8")
    sess_b = session_id.encode("utf-8")
    nonce_b = server_nonce.encode("utf-8")

    y_bytes = int_to_canonical_bytes(public_key_Y, p_byte_len)
    r_bytes = int_to_canonical_bytes(commitment_R, p_byte_len)

    buffer = bytearray()
    # 1. Domain Tag
    buffer.extend(len(domain_b).to_bytes(4, byteorder="big"))
    buffer.extend(domain_b)
    # 2. User ID Binding
    buffer.extend(len(user_b).to_bytes(4, byteorder="big"))
    buffer.extend(user_b)
    # 3. Session ID Binding
    buffer.extend(len(sess_b).to_bytes(4, byteorder="big"))
    buffer.extend(sess_b)
    # 4. Public Key Y (mod p)
    buffer.extend(y_bytes)
    # 5. Ephemeral Commitment R (mod p)
    buffer.extend(r_bytes)
    # 6. Server Challenge Nonce
    buffer.extend(len(nonce_b).to_bytes(4, byteorder="big"))
    buffer.extend(nonce_b)

    # SHA-256 Digest
    digest = hashlib.sha256(bytes(buffer)).digest()
    c_int = int.from_bytes(digest, byteorder="big")

    # Modulo subgroup order q
    c = c_int % subgroup_q
    # Standard Schnorr convention: ensure non-zero challenge
    if c == 0:
        c = 1

    return c
