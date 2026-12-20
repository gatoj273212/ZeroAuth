"""
ZeroAuth Backend: Authentication Service Module (Stage 9)
=========================================================
Implements the core business logic for user registration, challenge generation,
and Schnorr Zero-Knowledge Proof verification.

Privacy Invariant Enforcement:
- Rejects any request payload containing raw keystroke data, timing vectors, or private keys.
- Operates entirely on public cryptographic values (Y, R, s, c, nonce).
"""

import re
import uuid
from datetime import datetime, timezone, timedelta
from typing import Dict, Optional, Tuple, Any, Union

from backend.database import DatabaseManager
from backend.session_manager import SessionManager
from zeroauth_crypto.hashing import generate_secure_nonce
from zeroauth_crypto.key_generation import (
    SchnorrGroup,
    get_default_group,
    RFC5114_2048_256_GROUP
)
from zeroauth_crypto.schnorr import SchnorrProof
from zeroauth_crypto.verification import SchnorrVerifier


USERNAME_REGEX = re.compile(r"^[a-zA-Z0-9_]{3,32}$")
EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-.]+$")

FORBIDDEN_PRIVACY_KEYS = {
    "dwell", "flight", "latency", "keystroke", "biometric",
    "timing", "features", "private_key", "secret_x", "raw_timings", "model"
}


class PrivacyViolationError(ValueError):
    """Raised when request payload violates backend privacy boundaries."""
    pass


def assert_privacy_compliance(payload: Optional[Dict[str, Any]]):
    """
    Enforces the architectural invariant:
    Raw keystroke timings, behavioural features, ML models, and private keys
    MUST NEVER be transmitted to or received by the backend.
    """
    if not payload or not isinstance(payload, dict):
        return
    for k in payload.keys():
        k_lower = str(k).lower()
        for forbidden in FORBIDDEN_PRIVACY_KEYS:
            if forbidden in k_lower:
                raise PrivacyViolationError(
                    f"PRIVACY VIOLATION: Forbidden field '{k}' detected. "
                    "The ZeroAuth backend architecture strictly prohibits receiving "
                    "raw keystroke timing data, behavioural feature vectors, or private keys."
                )


class AuthService:
    """Authentication and registration service for the ZeroAuth backend."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        session_manager: SessionManager,
        group: Optional[SchnorrGroup] = None
    ):
        self.db = db_manager
        self.session_manager = session_manager
        self.group = group or get_default_group()
        self.verifier = SchnorrVerifier(group=self.group)

    # -------------------------------------------------------------
    # Registration Service
    # -------------------------------------------------------------
    def register_user(
        self,
        username: str,
        email: str,
        public_key_hex: str
    ) -> Tuple[bool, Optional[Dict[str, Any]], str, int]:
        """
        Registers a new user with their Schnorr public key Y.
        
        Returns:
            Tuple of (success: bool, result_dict, message: str, http_status: int)
        """
        # 1. Validate Username
        if not username or not isinstance(username, str):
            return False, None, "Username is required.", 400
        username = username.strip()
        if not USERNAME_REGEX.match(username):
            return False, None, "Username must be 3-32 alphanumeric characters or underscores.", 400

        # 2. Validate Email
        if not email or not isinstance(email, str):
            return False, None, "Email is required.", 400
        email = email.strip().lower()
        if not EMAIL_REGEX.match(email):
            return False, None, "Invalid email address format.", 400

        # 3. Validate Public Key Y
        if not public_key_hex or not isinstance(public_key_hex, str):
            return False, None, "Public key is required.", 400
        public_key_hex = public_key_hex.strip()

        try:
            public_key_int = int(public_key_hex, 16)
        except ValueError:
            return False, None, "Public key must be a valid hexadecimal string.", 400

        # Subgroup membership test (1 < Y < p - 1 and Y^q = 1 mod p)
        is_subgroup_valid, reason = self.group.validate_public_key(public_key_int)
        if not is_subgroup_valid:
            self.db.log_event("REGISTER", "REJECTED_INVALID_KEY")
            return False, None, f"Cryptographic public key validation failed: {reason}", 400

        # 4. Check Uniqueness in Database
        if self.db.get_user_by_username(username):
            return False, None, f"Username '{username}' is already registered.", 409

        if self.db.get_user_by_email(email):
            return False, None, f"Email '{email}' is already registered.", 409

        # 5. Persist User Record
        try:
            user_id = self.db.create_user(
                username=username,
                email=email,
                public_key_hex=public_key_hex
            )
            self.db.log_event("REGISTER", "SUCCESS", user_id=user_id)
            user_record = self.db.get_user_by_id(user_id)
            return True, user_record, "User registered successfully.", 201
        except Exception as e:
            self.db.log_event("REGISTER", "DATABASE_ERROR")
            return False, None, "Failed to register user due to an internal database error.", 500

    # -------------------------------------------------------------
    # Challenge Generation Service
    # -------------------------------------------------------------
    def issue_challenge(
        self,
        username: str,
        session_id: Optional[str] = None,
        ttl_seconds: int = 120
    ) -> Tuple[bool, Optional[Dict[str, Any]], str, int]:
        """
        Generates a fresh cryptographic challenge nonce bound to the user.
        
        Returns:
            Tuple of (success: bool, result_dict, message: str, http_status: int)
        """
        if not username or not isinstance(username, str):
            return False, None, "Username is required.", 400

        user = self.db.get_user_by_username(username.strip())
        if not user:
            return False, None, f"User '{username}' not found.", 404

        challenge_id = uuid.uuid4().hex
        nonce = generate_secure_nonce(32)
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).isoformat()

        self.db.create_challenge(
            challenge_id=challenge_id,
            user_id=user["id"],
            nonce=nonce,
            expires_at=expires_at
        )

        self.db.log_event("CHALLENGE_ISSUED", "SUCCESS", user_id=user["id"])

        result = {
            "challenge_id": challenge_id,
            "nonce": nonce,
            "expires_at": expires_at,
            "ttl_seconds": ttl_seconds,
            "session_id": session_id or challenge_id,
            "user_id": user["id"],
            "username": user["username"]
        }
        return True, result, "Challenge issued successfully.", 200

    # -------------------------------------------------------------
    # Authentication Service (Schnorr Proof Verification)
    # -------------------------------------------------------------
    def authenticate_user(
        self,
        username: str,
        challenge_id: str,
        commitment_R: Union[str, int],
        response_s: Union[str, int],
        session_id: Optional[str] = None
    ) -> Tuple[bool, Optional[Dict[str, Any]], str, int]:
        """
        Verifies a Schnorr Zero-Knowledge Proof and issues an authenticated session.
        
        Returns:
            Tuple of (success: bool, result_dict, message: str, http_status: int)
        """
        if not username:
            return False, None, "Username is required.", 400
        if not challenge_id:
            return False, None, "Challenge ID is required.", 400
        if commitment_R is None:
            return False, None, "Commitment R is required.", 400
        if response_s is None:
            return False, None, "Response s is required.", 400

        user = self.db.get_user_by_username(username.strip())
        if not user:
            self.db.log_event("AUTH_FAILED", "USER_NOT_FOUND")
            return False, None, "Invalid authentication credentials.", 401

        # 1. Retrieve Challenge Record
        challenge = self.db.get_challenge_by_id(challenge_id.strip())
        if not challenge:
            self.db.log_event("AUTH_FAILED", "CHALLENGE_NOT_FOUND", user_id=user["id"])
            return False, None, "Invalid or unrecognized challenge ID.", 401

        # 2. Verify User Binding
        if challenge["user_id"] != user["id"]:
            self.db.log_event("AUTH_FAILED", "CHALLENGE_USER_MISMATCH", user_id=user["id"])
            return False, None, "Challenge was issued to a different user identity.", 401

        # 3. Replay Protection: Check if already consumed
        if challenge["consumed"] == 1:
            self.db.log_event("REPLAY_ATTACK", "BLOCKED", user_id=user["id"])
            return False, None, "REPLAY ATTACK DETECTED: Challenge has already been consumed.", 401

        # 4. Expiration Check
        try:
            expires_at = datetime.fromisoformat(challenge["expires_at"])
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            if now > expires_at:
                # Burn expired challenge to prevent subsequent attempts
                self.db.mark_challenge_consumed(challenge_id)
                self.db.log_event("AUTH_FAILED", "CHALLENGE_EXPIRED", user_id=user["id"])
                return False, None, "EXPIRED CHALLENGE: Authentication challenge has timed out.", 401
        except Exception:
            return False, None, "Corrupted challenge expiration timestamp.", 500

        # 5. IMMEDIATELY Burn Challenge (Single-Use Enforcement)
        # Prevents race conditions or concurrent replays during verification computation
        consumed_ok = self.db.mark_challenge_consumed(challenge_id)
        if not consumed_ok:
            self.db.log_event("REPLAY_ATTACK", "BLOCKED_CONCURRENT", user_id=user["id"])
            return False, None, "REPLAY ATTACK DETECTED: Challenge was consumed concurrently.", 401

        # 6. Parse and Validate Numerical Public Parameters
        try:
            if isinstance(commitment_R, str):
                r_int = int(commitment_R.strip(), 16) if not commitment_R.isdigit() else int(commitment_R)
            else:
                r_int = int(commitment_R)

            if isinstance(response_s, str):
                s_int = int(response_s.strip(), 16) if not response_s.isdigit() else int(response_s)
            else:
                s_int = int(response_s)

            y_int = int(user["public_key"], 16)
        except Exception:
            self.db.log_event("AUTH_FAILED", "MALFORMED_PROOF_PARAMETERS", user_id=user["id"])
            return False, None, "Malformed cryptographic proof numbers.", 400

        # 7. Construct SchnorrProof
        proof_session_id = session_id or challenge_id
        proof = SchnorrProof(
            user_id=user["username"],
            session_id=proof_session_id,
            commitment_R=r_int,
            response_s=s_int,
            server_nonce=challenge["nonce"],
            group_name=self.group.name
        )

        # 8. Verify Discrete-Logarithm Equation: g^s == R * Y^c mod p
        # Notice: enforce_challenge_registry=False here because DB single-use is handled above
        verif_result = self.verifier.verify_proof(
            proof=proof,
            public_key_Y=y_int,
            enforce_challenge_registry=False
        )

        if not verif_result.is_valid:
            self.db.log_event("AUTH_FAILED", "PROOF_VERIFICATION_FAILED", user_id=user["id"])
            return False, None, "Schnorr Zero-Knowledge Proof verification failed. Authentication rejected.", 401

        # 9. Verification Succeeded: Create Active Session
        session_token, sess_expires = self.session_manager.create_session(user["id"])
        self.db.log_event("AUTH_SUCCESS", "SUCCESS", user_id=user["id"])

        auth_payload = {
            "authenticated": True,
            "session_token": session_token,
            "expires_at": sess_expires,
            "user": {
                "id": user["id"],
                "username": user["username"],
                "email": user["email"]
            }
        }
        return True, auth_payload, "Authentication successful.", 200
