"""
ZeroAuth Backend: SQLite Database Module (Stage 9)
==================================================
Manages relational database persistence for users, challenges, sessions,
and security audit logs using SQLite with foreign key constraints.

Database Schema:
1. users:
   - id: INTEGER PRIMARY KEY AUTOINCREMENT
   - username: TEXT UNIQUE NOT NULL
   - email: TEXT UNIQUE NOT NULL
   - public_key: TEXT NOT NULL (Schnorr public key Y as hex string)
   - created_at: TEXT NOT NULL (ISO 8601 UTC)
2. challenges:
   - id: TEXT PRIMARY KEY (UUID)
   - user_id: INTEGER NOT NULL, FOREIGN KEY (users.id)
   - nonce: TEXT UNIQUE NOT NULL
   - expires_at: TEXT NOT NULL (ISO 8601 UTC)
   - consumed: INTEGER DEFAULT 0 (0 = unconsumed, 1 = consumed)
3. sessions:
   - id: TEXT PRIMARY KEY (Secure session token hex)
   - user_id: INTEGER NOT NULL, FOREIGN KEY (users.id)
   - created_at: TEXT NOT NULL (ISO 8601 UTC)
   - expires_at: TEXT NOT NULL (ISO 8601 UTC)
   - revoked: INTEGER DEFAULT 0 (0 = active, 1 = revoked)
4. audit_logs:
   - id: INTEGER PRIMARY KEY AUTOINCREMENT
   - user_id: INTEGER, FOREIGN KEY (users.id)
   - event_type: TEXT NOT NULL
   - timestamp: TEXT NOT NULL (ISO 8601 UTC)
   - result: TEXT NOT NULL

Security Guarantees:
- Raw keystroke timings, features, and private keys are NEVER stored here.
- Enforces SQLite foreign key constraints (PRAGMA foreign_keys = ON).
- Uses parameterized queries exclusively to prevent SQL injection.
"""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

# Default SQLite database path
_CURRENT_DIR = Path(__file__).resolve().parent
_BASE_DIR = _CURRENT_DIR.parent
DEFAULT_DATABASE_PATH = _CURRENT_DIR / "zeroauth.db"


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL COLLATE NOCASE,
    email TEXT UNIQUE NOT NULL COLLATE NOCASE,
    public_key TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS challenges (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    nonce TEXT UNIQUE NOT NULL,
    expires_at TEXT NOT NULL,
    consumed INTEGER DEFAULT 0,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked INTEGER DEFAULT 0,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS passkeys (
    credential_id BLOB PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    public_key BLOB NOT NULL,
    sign_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS passkey_requests (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    purpose TEXT NOT NULL,
    challenge BLOB NOT NULL,
    session_ref TEXT,
    expires REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    event_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    result TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_users_username ON users (username);
CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);
CREATE INDEX IF NOT EXISTS idx_challenges_nonce ON challenges (nonce);
CREATE INDEX IF NOT EXISTS idx_challenges_user_id ON challenges (user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions (user_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_user_id ON audit_logs (user_id);
"""


class DatabaseManager:
    """Encapsulates SQLite connection lifecycle, schemas, and query execution."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None):
        if db_path is None:
            db_path = os.getenv("DATABASE_PATH", str(DEFAULT_DATABASE_PATH))
        self.db_path = str(db_path)
        self._shared_conn = None
        if self.db_path == ":memory:":
            self._shared_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared_conn.row_factory = sqlite3.Row
            self._shared_conn.execute("PRAGMA foreign_keys = ON;")
        self.init_db()

    @contextmanager
    def get_connection(self):
        """Context manager yielding SQLite connection with row_factory enabled."""
        if self._shared_conn is not None:
            try:
                yield self._shared_conn
                self._shared_conn.commit()
            except Exception:
                self._shared_conn.rollback()
                raise
        else:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def init_db(self):
        """Creates tables and indexes if they do not exist."""
        # If directory path does not exist for non-memory DB, create parent
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        with self.get_connection() as conn:
            conn.executescript(SCHEMA_SQL)
            if "auth_method" not in {row["name"] for row in conn.execute("PRAGMA table_info(sessions)")}:
                conn.execute("ALTER TABLE sessions ADD COLUMN auth_method TEXT NOT NULL DEFAULT 'Schnorr'")

    # -------------------------------------------------------------
    # User Operations
    # -------------------------------------------------------------
    def create_user(self, username: str, email: str, public_key_hex: str) -> int:
        """
        Registers a new user with their Schnorr public key.
        Returns user_id.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO users (username, email, public_key, created_at) VALUES (?, ?, ?, ?)",
                (username.strip(), email.strip().lower(), public_key_hex.strip(), now)
            )
            return cursor.lastrowid

    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Retrieves user by primary key ID."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT id, username, email, public_key, created_at FROM users WHERE id = ?",
                (user_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        """Retrieves user by case-insensitive username."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT id, username, email, public_key, created_at FROM users WHERE username = ?",
                (username.strip(),)
            ).fetchone()
            return dict(row) if row else None

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        """Retrieves user by case-insensitive email."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT id, username, email, public_key, created_at FROM users WHERE email = ?",
                (email.strip().lower(),)
            ).fetchone()
            return dict(row) if row else None

    # -------------------------------------------------------------
    # Challenge Operations
    # -------------------------------------------------------------
    def create_challenge(self, challenge_id: str, user_id: int, nonce: str, expires_at: str) -> str:
        """Stores a fresh authentication challenge nonce."""
        with self.get_connection() as conn:
            conn.execute(
                "INSERT INTO challenges (id, user_id, nonce, expires_at, consumed) VALUES (?, ?, ?, ?, 0)",
                (challenge_id, user_id, nonce, expires_at)
            )
            return challenge_id

    def get_challenge_by_id(self, challenge_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves challenge by ID."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT id, user_id, nonce, expires_at, consumed FROM challenges WHERE id = ?",
                (challenge_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_challenge_by_nonce(self, nonce: str) -> Optional[Dict[str, Any]]:
        """Retrieves challenge by nonce."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT id, user_id, nonce, expires_at, consumed FROM challenges WHERE nonce = ?",
                (nonce,)
            ).fetchone()
            return dict(row) if row else None

    def mark_challenge_consumed(self, challenge_id: str) -> bool:
        """
        Marks challenge as consumed (single-use enforcement).
        Returns True if transition from consumed=0 to consumed=1 succeeded.
        """
        with self.get_connection() as conn:
            cursor = conn.execute(
                "UPDATE challenges SET consumed = 1 WHERE id = ? AND consumed = 0",
                (challenge_id,)
            )
            return cursor.rowcount > 0

    # -------------------------------------------------------------
    # Session Operations
    # -------------------------------------------------------------
    def create_session(self, session_id: str, user_id: int, expires_at: str, method: str = "Schnorr") -> str:
        """Stores an active authenticated session token."""
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            conn.execute(
                "INSERT INTO sessions (id, user_id, created_at, expires_at, revoked, auth_method) VALUES (?, ?, ?, ?, 0, ?)",
                (session_id, user_id, now, expires_at, method)
            )
            return session_id

    def get_session_by_id(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves session record by token ID."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT id, user_id, created_at, expires_at, revoked, auth_method FROM sessions WHERE id = ?",
                (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def revoke_session(self, session_id: str) -> bool:
        """Marks session as revoked on logout."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "UPDATE sessions SET revoked = 1 WHERE id = ? AND revoked = 0",
                (session_id,)
            )
            return cursor.rowcount > 0

    # -------------------------------------------------------------
    # Audit Log Operations
    # -------------------------------------------------------------
    def log_event(
        self,
        event_type: str,
        result: str,
        user_id: Optional[int] = None
    ) -> int:
        """Appends an event to the security audit trail."""
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO audit_logs (user_id, event_type, timestamp, result) VALUES (?, ?, ?, ?)",
                (user_id, event_type, now, result)
            )
            return cursor.lastrowid

    def get_user_audit_logs(self, user_id: int, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieves recent audit logs for user dashboard."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT id, user_id, event_type, timestamp, result FROM audit_logs WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit)
            ).fetchall()
            return [dict(r) for r in rows]
