"""
ZeroAuth Backend: Session Management Module (Stage 9)
=====================================================
Manages authenticated session lifecycle, high-entropy token generation,
revocation, expiration validation, and secure cookie configuration.

Security Standards:
- Session IDs generated using CSPRNG (secrets.token_hex(32) -> 256 bits entropy).
- Sessions are stored in the database with strict expiration (default 24 hours).
- HTTP-Only, SameSite=Strict cookies to defend against XSS and CSRF attacks.
- Explicit session revocation on logout.
"""

import secrets
from datetime import datetime, timezone, timedelta
from typing import Dict, Optional, Tuple, Any

from backend.database import DatabaseManager


SESSION_COOKIE_NAME = "zeroauth_session"
DEFAULT_SESSION_TTL_HOURS = 24


class SessionManager:
    """Manages active authenticated sessions for ZeroAuth."""

    def __init__(self, db_manager: DatabaseManager, session_ttl_hours: int = DEFAULT_SESSION_TTL_HOURS):
        self.db = db_manager
        self.session_ttl_hours = session_ttl_hours

    def create_session(self, user_id: int, method: str = "Schnorr") -> Tuple[str, str]:
        """
        Generates a fresh high-entropy session token and records it in database.
        Returns Tuple of (session_id, expires_at_iso).
        """
        # 256-bit cryptographically secure random session token
        session_id = secrets.token_hex(32)
        
        expires_at = (datetime.now(timezone.utc) + timedelta(hours=self.session_ttl_hours)).isoformat()
        self.db.create_session(
            session_id=session_id,
            user_id=user_id,
            expires_at=expires_at, method=method
        )
        return session_id, expires_at

    def validate_session(self, session_id: Optional[str]) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """
        Validates an active session token.
        
        Returns:
            Tuple of (is_valid, user_dict, rationale).
        """
        if not session_id or not isinstance(session_id, str):
            return False, None, "Missing or invalid session token."

        session_record = self.db.get_session_by_id(session_id)
        if not session_record:
            return False, None, "Session not found."

        if session_record["revoked"] == 1:
            return False, None, "Session has been revoked."

        # Parse expiration
        try:
            expires_at = datetime.fromisoformat(session_record["expires_at"])
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            if now > expires_at:
                return False, None, "Session has expired."
        except Exception:
            return False, None, "Invalid expiration format in session record."

        # Fetch associated user
        user = self.db.get_user_by_id(session_record["user_id"])
        if not user:
            return False, None, "User associated with session not found."

        return True, user, "Session is valid and active."

    def revoke_session(self, session_id: Optional[str]) -> bool:
        """Revokes an active session."""
        if not session_id:
            return False
        return self.db.revoke_session(session_id)
