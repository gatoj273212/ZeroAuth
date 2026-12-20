"""
ZeroAuth Cryptography Module: Key Generation and Subgroup Parameters (Stage 8)
=============================================================================
Manages cryptographically sound group parameters, keypair generation, and
subgroup membership validation for Schnorr Zero-Knowledge Proofs.

Standard Subgroup:
- RFC 5114 Section 2.3: 2048-bit MODP Group with 256-bit Prime Order Subgroup.
  p: 2048-bit prime
  q: 256-bit prime subgroup order dividing (p - 1)
  g: Subgroup generator of order q (g^q mod p == 1)

Mathematical Invariants & Security Guarantees:
- Private Key x: Selected cryptographically uniformly at random in [1, q - 1].
- Public Key Y: Y = g^x mod p.
- Subgroup Membership Check: Y^q mod p == 1 ensures public keys lie strictly
  within the prime-order subgroup, defeating small-subgroup confinement attacks.
- Client-Side Isolation: Private keys are NEVER transmitted to or stored on server.
"""

import secrets
from typing import Dict, Optional, Tuple, Any

from zeroauth_crypto.rfc5114_params import (
    RFC5114_P,
    RFC5114_Q,
    RFC5114_G,
    RFC5114_P_HEX,
    RFC5114_Q_HEX,
    RFC5114_G_HEX
)


class SchnorrGroup:
    """
    Represents a prime field with a prime-order subgroup (p, q, g)
    suitable for discrete-logarithm cryptosystems.
    """

    def __init__(self, p: int, q: int, g: int, name: str = "CustomGroup"):
        """
        Initializes and validates mathematical subgroup consistency.
        
        Args:
            p: Large prime modulus.
            q: Prime order of subgroup; must divide (p - 1).
            g: Generator element in Z_p* of order q (g^q mod p == 1).
            name: Human-readable identifier.
        """
        self.p = p
        self.q = q
        self.g = g
        self.name = name
        self.p_bit_len = p.bit_length()
        self.q_bit_len = q.bit_length()
        self.p_byte_len = (self.p_bit_len + 7) // 8
        self.q_byte_len = (self.q_bit_len + 7) // 8

        # Perform one-time parameter validation
        self._validate_parameters()

    def _validate_parameters(self):
        """Verifies fundamental subgroup invariants: q | (p - 1) and g^q = 1 mod p."""
        if self.p <= 3 or self.q <= 2:
            raise ValueError(f"Parameters p ({self.p}) and q ({self.q}) must be large primes.")
        if (self.p - 1) % self.q != 0:
            raise ValueError(f"Subgroup order q must divide (p - 1) in group '{self.name}'.")
        if not (1 < self.g < self.p):
            raise ValueError(f"Generator g must be in range (1, p-1) in group '{self.name}'.")
        if pow(self.g, self.q, self.p) != 1:
            raise ValueError(f"Generator g does not generate order q in group '{self.name}' (g^q mod p != 1).")

    def validate_public_key(self, Y: int) -> Tuple[bool, str]:
        """
        Validates that public key Y resides strictly within the prime-order subgroup.
        Checks:
        1. 1 < Y < p - 1
        2. Y^q mod p == 1 (Subgroup membership test)
        """
        if not isinstance(Y, int):
            return False, "Public key Y must be an integer."
        if Y <= 1 or Y >= self.p - 1:
            return False, f"Public key Y out of bounds (must satisfy 1 < Y < p - 1, got {Y})."
        if pow(Y, self.q, self.p) != 1:
            return False, "Subgroup membership validation failed: Y^q mod p != 1. Potential small-subgroup attack."
        return True, "Public key is a valid element of the prime-order subgroup."

    def validate_private_key(self, x: int) -> Tuple[bool, str]:
        """Validates that private key x is an integer in [1, q - 1]."""
        if not isinstance(x, int):
            return False, "Private key x must be an integer."
        if x < 1 or x >= self.q:
            return False, f"Private key x out of range (must satisfy 1 <= x < q, got {x})."
        return True, "Private key is in valid range [1, q - 1]."

    def to_dict(self) -> Dict[str, Any]:
        """Exports group parameters as hex strings."""
        return {
            "name": self.name,
            "p_hex": hex(self.p)[2:],
            "q_hex": hex(self.q)[2:],
            "g_hex": hex(self.g)[2:],
            "p_bits": self.p_bit_len,
            "q_bits": self.q_bit_len
        }


# Standard RFC 5114 2048-bit group with 256-bit prime subgroup
RFC5114_2048_256_GROUP = SchnorrGroup(
    p=RFC5114_P,
    q=RFC5114_Q,
    g=RFC5114_G,
    name="RFC5114-2048-MODP-256-Subgroup"
)

# Test fixture only. Both p and q are prime, p = 2q + 1, and g has order q.
TEST_TOY_GROUP = SchnorrGroup(
    p=10007,
    q=5003,
    g=4,
    name="Test-Toy-Subgroup-10007"
)


def get_default_group() -> SchnorrGroup:
    """Returns the default cryptographic subgroup (RFC 5114 2048/256)."""
    return RFC5114_2048_256_GROUP


def generate_keypair(group: Optional[SchnorrGroup] = None) -> Tuple[int, int]:
    """
    Generates a fresh Schnorr discrete-logarithm keypair (x, Y).
    
    1. Selects private key x uniformly at random from [1, q - 1] using CSPRNG.
    2. Computes public key Y = g^x mod p.
    3. Validates public key subgroup membership.

    Returns:
        Tuple of (private_key_x, public_key_Y).
    """
    if group is None:
        group = get_default_group()

    # Cryptographically secure random integer in [1, q - 1]
    # secrets.randbelow(n) returns a random int in [0, n - 1]
    # So 1 + secrets.randbelow(q - 1) is in [1, q - 1]
    x = 1 + secrets.randbelow(group.q - 1)

    # Compute public key Y = g^x mod p
    Y = pow(group.g, x, group.p)

    # Sanity-check subgroup membership
    is_valid, reason = group.validate_public_key(Y)
    if not is_valid:
        raise RuntimeError(f"Generated public key failed validation: {reason}")

    return x, Y


def export_public_key_record(
    user_id: str,
    public_key_Y: int,
    group: Optional[SchnorrGroup] = None
) -> Dict[str, Any]:
    """
    Exports the public key in a canonical format safe to store on the server.
    CRITICAL: Never contains or reveals the private key x.
    """
    if group is None:
        group = get_default_group()

    is_valid, reason = group.validate_public_key(public_key_Y)
    if not is_valid:
        raise ValueError(f"Cannot export invalid public key: {reason}")

    return {
        "user_id": user_id,
        "public_key_Y": hex(public_key_Y)[2:],
        "public_key_int": public_key_Y,
        "group_name": group.name,
        "p_bits": group.p_bit_len,
        "q_bits": group.q_bit_len
    }


def import_public_key_from_hex(hex_str: str, group: Optional[SchnorrGroup] = None) -> int:
    """Imports and validates a public key from hex representation."""
    if group is None:
        group = get_default_group()
    Y = int(hex_str, 16)
    is_valid, reason = group.validate_public_key(Y)
    if not is_valid:
        raise ValueError(f"Imported public key is invalid: {reason}")
    return Y
