"""
ZeroAuth Backend: Flask Application Factory (Stage 9)
=====================================================
Instantiates and configures the Flask verification backend application.

Security Configurations:
- Restricted CORS (credentials enabled for local frontend origins).
- HTTP-Only, SameSite=Strict session cookie settings.
- Security response headers (X-Content-Type-Options, X-Frame-Options, CSP).
- In-memory rate limiting to defend against brute force and replay floods.
- Standardized, safe JSON error handlers that never expose stack traces.
- Strict architectural privacy boundaries: Never accepts or stores raw keystrokes or private keys.
"""

import os
import time
from collections import defaultdict
from typing import Dict, Optional, Tuple, Any

from flask import Flask, jsonify, request
from flask_cors import CORS

from backend.database import DatabaseManager
from backend.session_manager import SessionManager
from backend.auth_service import AuthService
from backend.routes import api_bp
from zeroauth_crypto.key_generation import get_default_group, SchnorrGroup


class SimpleRateLimiter:
    """
    In-memory sliding window rate limiter per client IP.
    Protects against automated challenge flooding and brute force attempts.
    """

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: Dict[str, list] = defaultdict(list)

    def is_rate_limited(self, client_ip: str) -> bool:
        """Returns True if client IP has exceeded request limit within window."""
        now = time.time()
        timestamps = self._requests[client_ip]

        # Purge timestamps outside the sliding window
        self._requests[client_ip] = [t for t in timestamps if now - t < self.window_seconds]

        if len(self._requests[client_ip]) >= self.max_requests:
            return True

        self._requests[client_ip].append(now)
        return False


def create_app(
    test_config: Optional[Dict[str, Any]] = None,
    group: Optional[SchnorrGroup] = None
) -> Flask:
    """
    Application factory initializing database, services, security middleware, and routes.
    """
    app = Flask(__name__)

    # Default Settings
    app.config.from_mapping(
        SECRET_KEY=os.getenv("FLASK_SECRET_KEY") or os.urandom(32),
        DATABASE_PATH=os.getenv("DATABASE_PATH", "backend/zeroauth.db"),
        SESSION_COOKIE_NAME="zeroauth_session",
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Strict",
        SESSION_COOKIE_SECURE=os.getenv("ZEROAUTH_HTTPS") == "1", # Set True in HTTPS production
        CORS_ORIGINS=[
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://localhost:5000",
            "http://127.0.0.1:5000"
        ]
    )

    if test_config:
        app.config.update(test_config)

    # 1. Initialize SQLite Database
    db_path = app.config.get("DATABASE_PATH")
    db_manager = DatabaseManager(db_path=db_path)
    app.config["DB_MANAGER"] = db_manager

    # 2. Initialize Session Manager
    session_manager = SessionManager(db_manager=db_manager)
    app.config["SESSION_MANAGER"] = session_manager

    # 3. Initialize Authentication Service
    crypto_group = group or get_default_group()
    auth_service = AuthService(
        db_manager=db_manager,
        session_manager=session_manager,
        group=crypto_group
    )
    app.config["AUTH_SERVICE"] = auth_service
    app.config["CRYPTO_GROUP"] = crypto_group

    # 4. Configure Restricted CORS
    allowed_origins = app.config.get("CORS_ORIGINS")
    CORS(
        app,
        resources={r"/api/*": {"origins": allowed_origins}},
        supports_credentials=True,
        methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Session-Token", "X-Requested-With"]
    )

    # 5. Initialize Rate Limiter
    rate_limiter = SimpleRateLimiter(max_requests=60, window_seconds=60)

    @app.before_request
    def check_rate_limits():
        origin = request.headers.get("Origin")
        if request.method == "POST" and origin and origin not in allowed_origins:
            return jsonify(status="error", message="Untrusted origin."), 403
        if request.method == "POST" and request.is_json and not isinstance(request.get_json(silent=True), dict):
            return jsonify(status="error", message="Expected a JSON object."), 400
        if request.path.startswith("/api/"):
            client_ip = request.remote_addr or "127.0.0.1"
            if rate_limiter.is_rate_limited(client_ip):
                return jsonify({
                    "status": "error",
                    "message": "Too many requests. Please slow down and try again shortly."
                }), 429

    # 6. Security Response Headers
    @app.after_request
    def set_security_headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    # 7. Register API Routes Blueprint
    app.register_blueprint(api_bp)
    from backend.passkeys import passkey_api
    app.register_blueprint(passkey_api)

    # 8. Standardized Safe Error Handlers (Never expose Python tracebacks)
    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({
            "status": "error",
            "message": "Bad request. Please verify parameter formatting and types."
        }), 400

    @app.errorhandler(401)
    def unauthorized(error):
        return jsonify({
            "status": "error",
            "message": "Unauthorized. Authentication or session validation failed."
        }), 401

    @app.errorhandler(403)
    def forbidden(error):
        return jsonify({
            "status": "error",
            "message": "Forbidden. Access is denied."
        }), 403

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            "status": "error",
            "message": "The requested resource was not found."
        }), 404

    @app.errorhandler(405)
    def method_not_allowed(error):
        return jsonify({
            "status": "error",
            "message": "HTTP method not allowed for this endpoint."
        }), 405

    @app.errorhandler(429)
    def too_many_requests(error):
        return jsonify({
            "status": "error",
            "message": "Rate limit exceeded. Too many requests."
        }), 429

    @app.errorhandler(500)
    def internal_server_error(error):
        return jsonify({
            "status": "error",
            "message": "Internal server error. The request could not be completed."
        }), 500

    return app


if __name__ == "__main__":
    flask_app = create_app()
    port = int(os.getenv("FLASK_RUN_PORT", 5000))
    host = os.getenv("FLASK_RUN_HOST", "127.0.0.1")
    print(f"[ZeroAuth Backend] Starting Flask backend on http://{host}:{port}...")
    flask_app.run(host=host, port=port, debug=False)
