"""
ZeroAuth Backend Package
========================
Exports the Flask application factory and core database/service managers.
"""

def create_app(*args, **kwargs):
    """Import the factory lazily so python -m backend.app executes it only once."""
    from backend.app import create_app as factory
    return factory(*args, **kwargs)


from backend.database import DatabaseManager
from backend.session_manager import SessionManager
from backend.auth_service import AuthService

__all__ = [
    "create_app",
    "DatabaseManager",
    "SessionManager",
    "AuthService"
]
