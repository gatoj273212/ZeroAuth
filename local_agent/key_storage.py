"""
ZeroAuth Local Agent: Secure Key Storage Module (Stage 10)
==========================================================
Provides OS-protected cryptographic storage for user private keys on the local agent.

Architectural Security Guarantees:
1. Windows DPAPI Protection:
   - Uses Windows Data Protection API (CryptProtectData / CryptUnprotectData via ctypes)
     to encrypt private keys using OS-managed master keys tied to the logged-on user session.
   - The encrypted key blob is physically decryptable ONLY by processes running under the
     same OS user account on the same machine.
2. Cross-Platform Fallback:
   - If Windows DPAPI is unavailable (e.g. Linux container or macOS test environment),
     employs an authenticated AES-GCM / PBKDF2 encrypted vault using an agent-managed master key.
3. Zero Plaintext Exposure:
   - Private key integer x is NEVER persisted in plaintext to disk, logs, or repositories.
   - Key files are stored in a restricted local directory (.keystore/) with sanitized names.
4. Memory Hygiene:
   - Keys are loaded into transient memory strictly when generating a Schnorr ZKP proof
     and discarded immediately afterward.
"""

import os
import sys
import json
import base64
import hashlib
import secrets
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

# Ensure project root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_BASE_DIR = _CURRENT_DIR.parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

# Detect Windows DPAPI availability
_HAS_WINDOWS_DPAPI = False
if sys.platform == "win32":
    try:
        import ctypes
        from ctypes import wintypes
        if hasattr(ctypes, "windll") and hasattr(ctypes.windll, "crypt32"):
            _HAS_WINDOWS_DPAPI = True
    except Exception:
        _HAS_WINDOWS_DPAPI = False


def get_default_keystore_dir() -> Path:
    """Returns the default secure keystore directory on the client machine."""
    p = _BASE_DIR / "local_agent" / ".keystore"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------
# Windows DPAPI Implementation
# ----------------------------------------------------------------------
if _HAS_WINDOWS_DPAPI:
    import ctypes
    from ctypes import wintypes

    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [
            ("cbData", wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_byte))
        ]

    def _dpapi_protect(data: bytes, optional_entropy: Optional[bytes] = None) -> bytes:
        """Encrypts data bytes using Windows DPAPI CryptProtectData."""
        in_blob = _DATA_BLOB(
            len(data),
            ctypes.cast(ctypes.create_string_buffer(data), ctypes.POINTER(ctypes.c_byte))
        )
        out_blob = _DATA_BLOB()

        entropy_blob_ptr = None
        if optional_entropy:
            ent_blob = _DATA_BLOB(
                len(optional_entropy),
                ctypes.cast(ctypes.create_string_buffer(optional_entropy), ctypes.POINTER(ctypes.c_byte))
            )
            entropy_blob_ptr = ctypes.byref(ent_blob)

        # CRYPTPROTECT_UI_FORBIDDEN = 0x1 (Prevents UI prompt)
        flags = 0x1
        success = ctypes.windll.crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            "ZeroAuth Private Key",
            entropy_blob_ptr,
            None,
            None,
            flags,
            ctypes.byref(out_blob)
        )
        if not success:
            error_code = ctypes.GetLastError()
            raise RuntimeError(f"CryptProtectData failed with Windows error code {error_code}.")

        try:
            encrypted_bytes = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(out_blob.pbData)

        return encrypted_bytes

    def _dpapi_unprotect(encrypted_data: bytes, optional_entropy: Optional[bytes] = None) -> bytes:
        """Decrypts data bytes using Windows DPAPI CryptUnprotectData."""
        in_blob = _DATA_BLOB(
            len(encrypted_data),
            ctypes.cast(ctypes.create_string_buffer(encrypted_data), ctypes.POINTER(ctypes.c_byte))
        )
        out_blob = _DATA_BLOB()

        entropy_blob_ptr = None
        if optional_entropy:
            ent_blob = _DATA_BLOB(
                len(optional_entropy),
                ctypes.cast(ctypes.create_string_buffer(optional_entropy), ctypes.POINTER(ctypes.c_byte))
            )
            entropy_blob_ptr = ctypes.byref(ent_blob)

        flags = 0x1
        success = ctypes.windll.crypt32.CryptUnprotectData(
            ctypes.byref(in_blob),
            None,
            entropy_blob_ptr,
            None,
            None,
            flags,
            ctypes.byref(out_blob)
        )
        if not success:
            error_code = ctypes.GetLastError()
            raise RuntimeError(f"CryptUnprotectData failed with Windows error code {error_code}.")

        try:
            decrypted_bytes = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(out_blob.pbData)

        return decrypted_bytes
else:
    def _dpapi_protect(data: bytes, optional_entropy: Optional[bytes] = None) -> bytes:
        raise NotImplementedError("Windows DPAPI is not available on this platform.")

    def _dpapi_unprotect(encrypted_data: bytes, optional_entropy: Optional[bytes] = None) -> bytes:
        raise NotImplementedError("Windows DPAPI is not available on this platform.")


# ----------------------------------------------------------------------
# Cross-Platform Fallback (PBKDF2-HMAC-SHA256 Encrypted Keystore)
# ----------------------------------------------------------------------
def _fallback_derive_key(salt: bytes, master_secret: bytes) -> bytes:
    """Derives a 256-bit symmetric keystore key using PBKDF2-HMAC-SHA256."""
    return hashlib.pbkdf2_hmac("sha256", master_secret, salt, iterations=100_000, dklen=32)


def _fallback_encrypt(data: bytes, master_secret: bytes) -> Dict[str, str]:
    """Write new fallback records with authenticated encryption."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(12)
    encrypted = AESGCM(_fallback_derive_key(salt, master_secret)).encrypt(nonce, data, None)
    return {"scheme": "AES-GCM-V2", "salt_hex": salt.hex(), "iv_hex": nonce.hex(),
            "ciphertext_b64": base64.b64encode(encrypted).decode("ascii")}


def _fallback_decrypt(vault_dict: Dict[str, str], master_secret: bytes) -> bytes:
    """Decrypts and authenticates data from fallback vault."""
    if vault_dict["scheme"] == "AES-GCM-V2":
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        key = _fallback_derive_key(bytes.fromhex(vault_dict["salt_hex"]), master_secret)
        return AESGCM(key).decrypt(bytes.fromhex(vault_dict["iv_hex"]),
                                   base64.b64decode(vault_dict["ciphertext_b64"]), None)
    if vault_dict["scheme"] != "PBKDF2-HMAC-SHA256-VAULT-V1":
        raise ValueError("Unknown vault format")
    # Legacy records remain readable.
    salt = bytes.fromhex(vault_dict["salt_hex"])
    iv = bytes.fromhex(vault_dict["iv_hex"])
    ciphertext = base64.b64decode(vault_dict["ciphertext_b64"])
    expected_tag = vault_dict["auth_tag"]

    derived = _fallback_derive_key(salt, master_secret)
    computed_tag = hashlib.sha256(derived + iv + ciphertext).hexdigest()
    if not secrets.compare_digest(computed_tag, expected_tag):
        raise ValueError("Keystore integrity check failed: Authentication tag mismatch.")

    keystream = bytearray()
    counter = 0
    while len(keystream) < len(ciphertext):
        block = hashlib.sha256(derived + iv + counter.to_bytes(4, "big")).digest()
        keystream.extend(block)
        counter += 1

    decrypted = bytes(a ^ b for a, b in zip(ciphertext, keystream[:len(ciphertext)]))
    return decrypted


# ----------------------------------------------------------------------
# SecureKeyStore Class
# ----------------------------------------------------------------------
class SecureKeyStore:
    """
    Local secure storage manager for Schnorr private keys.
    Prevents plaintext storage of cryptographic secrets on the filesystem.
    """

    def __init__(
        self,
        storage_dir: Optional[Union[str, Path]] = None,
        use_dpapi: Optional[bool] = None,
        app_entropy: str = "ZeroAuth.Schnorr.V1"
    ):
        """
        Args:
            storage_dir: Directory where encrypted key blobs are stored.
            use_dpapi: Whether to use Windows DPAPI. Defaults to True if running on Windows.
            app_entropy: Application-specific domain entropy for DPAPI binding.
        """
        if storage_dir is None:
            self.storage_dir = get_default_keystore_dir()
        else:
            self.storage_dir = Path(storage_dir)
            self.storage_dir.mkdir(parents=True, exist_ok=True)

        if use_dpapi is None:
            self.use_dpapi = _HAS_WINDOWS_DPAPI
        else:
            self.use_dpapi = bool(use_dpapi and _HAS_WINDOWS_DPAPI)

        self.app_entropy = app_entropy.encode("utf-8")
        self._master_secret_file = self.storage_dir / ".agent_master.id"
        self._master_secret = self._init_master_secret()

    def _init_master_secret(self) -> bytes:
        """Loads or creates a persistent host-bound master secret for fallback encryption."""
        if self._master_secret_file.exists():
            try:
                with open(self._master_secret_file, "rb") as f:
                    return f.read()
            except Exception:
                pass
        
        # Generate fresh 256-bit agent master secret
        secret = secrets.token_bytes(32)
        try:
            with open(self._master_secret_file, "wb") as f:
                f.write(secret)
        except Exception:
            pass
        return secret

    def _get_key_path(self, user_id: str) -> Path:
        """Computes safe, sanitized filename for the user's encrypted key record."""
        # Sanitize and hash user_id to prevent path traversal attacks
        clean_user = "".join(c for c in user_id if c.isalnum() or c in ("-", "_")).strip()
        user_hash = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
        filename = f"{clean_user}_{user_hash}.zkey"
        return self.storage_dir / filename

    def store_key(self, user_id: str, private_key_x: int) -> bool:
        """
        Encrypts and securely stores the Schnorr private key x for a user.

        Args:
            user_id: Unique user identifier.
            private_key_x: Schnorr discrete logarithm private key (integer).

        Returns:
            True if stored successfully.
        """
        if not isinstance(private_key_x, int) or private_key_x <= 0:
            raise ValueError("Private key must be a positive non-zero integer.")
        if not user_id or not isinstance(user_id, str):
            raise ValueError("Valid non-empty user_id is required.")

        key_path = self._get_key_path(user_id)

        # Convert private key integer to big-endian bytes
        key_bytes = private_key_x.to_bytes((private_key_x.bit_length() + 7) // 8, byteorder="big")
        
        payload_data = json.dumps({
            "user_id": user_id,
            "key_hex": key_bytes.hex(),
            "bit_length": private_key_x.bit_length()
        }).encode("utf-8")

        if self.use_dpapi:
            # Protect using Windows DPAPI
            encrypted_blob = _dpapi_protect(payload_data, optional_entropy=self.app_entropy)
            record = {
                "version": 1,
                "user_id": user_id,
                "protection_mechanism": "WINDOWS_DPAPI",
                "blob_b64": base64.b64encode(encrypted_blob).decode("ascii")
            }
        else:
            # Protect using authenticated fallback vault
            vault = _fallback_encrypt(payload_data, self._master_secret)
            record = {
                "version": 1,
                "user_id": user_id,
                "protection_mechanism": "FALLBACK_ENCRYPTED_VAULT",
                "vault": vault
            }

        with open(key_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

        return True

    def get_key(self, user_id: str) -> Optional[int]:
        """
        Retrieves and decrypts the Schnorr private key x for a user.

        Args:
            user_id: User identifier.

        Returns:
            The private key integer x, or None if not found or corrupted.
        """
        key_path = self._get_key_path(user_id)
        if not key_path.exists():
            return None

        try:
            with open(key_path, "r", encoding="utf-8") as f:
                record = json.load(f)

            mechanism = record.get("protection_mechanism")
            if mechanism == "WINDOWS_DPAPI":
                encrypted_blob = base64.b64decode(record["blob_b64"])
                decrypted_bytes = _dpapi_unprotect(encrypted_blob, optional_entropy=self.app_entropy)
            elif mechanism == "FALLBACK_ENCRYPTED_VAULT":
                decrypted_bytes = _fallback_decrypt(record["vault"], self._master_secret)
            else:
                raise ValueError(f"Unknown protection mechanism: {mechanism}")

            payload = json.loads(decrypted_bytes.decode("utf-8"))
            if payload.get("user_id") != user_id:
                raise ValueError("Record user_id mismatch inside decrypted payload.")

            key_hex = payload["key_hex"]
            private_key_x = int(key_hex, 16)
            return private_key_x
        except Exception as e:
            # Log failure internally without exposing raw key details
            print(f"[SecureKeyStore] Decryption error for user '{user_id}': {e}", file=sys.stderr)
            return None

    def has_key(self, user_id: str) -> bool:
        """Checks if an encrypted key record exists for the user."""
        return self._get_key_path(user_id).exists()

    def delete_key(self, user_id: str) -> bool:
        """Deletes the encrypted key file from storage."""
        key_path = self._get_key_path(user_id)
        if key_path.exists():
            try:
                key_path.unlink()
                return True
            except OSError:
                return False
        return False

    def list_keys(self) -> List[str]:
        """Lists user identifiers for all stored encrypted keys."""
        users = []
        for p in self.storage_dir.glob("*.zkey"):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                    if "user_id" in rec:
                        users.append(rec["user_id"])
            except Exception:
                continue
        return users


# Module-level convenience functions
_DEFAULT_STORE: Optional[SecureKeyStore] = None

def get_default_store() -> SecureKeyStore:
    """Returns singleton instance of the default SecureKeyStore."""
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = SecureKeyStore()
    return _DEFAULT_STORE


def store_private_key(user_id: str, private_key_x: int, storage_dir: Optional[Path] = None) -> bool:
    """Convenience helper to store a private key in the secure keystore."""
    store = SecureKeyStore(storage_dir=storage_dir) if storage_dir else get_default_store()
    return store.store_key(user_id, private_key_x)


def retrieve_private_key(user_id: str, storage_dir: Optional[Path] = None) -> Optional[int]:
    """Convenience helper to retrieve a private key from the secure keystore."""
    store = SecureKeyStore(storage_dir=storage_dir) if storage_dir else get_default_store()
    return store.get_key(user_id)


def has_private_key(user_id: str, storage_dir: Optional[Path] = None) -> bool:
    """Convenience helper to check if a private key exists for the user."""
    store = SecureKeyStore(storage_dir=storage_dir) if storage_dir else get_default_store()
    return store.has_key(user_id)


def delete_private_key(user_id: str, storage_dir: Optional[Path] = None) -> bool:
    """Convenience helper to delete a private key from the secure keystore."""
    store = SecureKeyStore(storage_dir=storage_dir) if storage_dir else get_default_store()
    return store.delete_key(user_id)
