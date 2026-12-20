"""
ZeroAuth Backend: REST API Routes (Stage 9)
===========================================
Defines the REST endpoints for ZeroAuth passwordless authentication:
- POST /api/register
- POST /api/challenge
- POST /api/authenticate
- POST /api/logout
- GET  /api/dashboard

Privacy Invariant Enforcement:
- Rejects any payload containing raw keystroke timing data or private keys.
- Operates strictly on public cryptographic values.
- Employs secure HTTP-only cookies and Authorization headers for session tracking.
"""

import hashlib
from functools import wraps
from flask import Blueprint, request, jsonify, make_response, current_app

from backend.auth_service import AuthService, assert_privacy_compliance, PrivacyViolationError
from backend.session_manager import SESSION_COOKIE_NAME


api_bp = Blueprint("api", __name__, url_prefix="/api")


def get_auth_service() -> AuthService:
    """Helper to retrieve configured AuthService instance from app context."""
    return current_app.config["AUTH_SERVICE"]


def extract_session_token() -> str:
    """
    Extracts session token from HTTP-only cookie or Authorization header.
    Supports both browser cookies and Bearer token headers.
    """
    # 1. Check HTTP-Only Cookie
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if token:
        return token

    # 2. Check Authorization Header: 'Bearer <token>'
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:].strip()

    # 3. Check X-Session-Token custom header
    return request.headers.get("X-Session-Token", "").strip()


def require_authenticated_session(f):
    """Decorator guarding protected endpoints; validates session lifecycle."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        session_token = extract_session_token()
        if not session_token:
            return jsonify({
                "status": "error",
                "message": "Authentication required. Missing session token."
            }), 401

        session_mgr = current_app.config["SESSION_MANAGER"]
        is_valid, user, reason = session_mgr.validate_session(session_token)
        if not is_valid:
            return jsonify({
                "status": "error",
                "message": f"Unauthorized: {reason}"
            }), 401

        # Attach validated user and session token to request context
        request.current_user = user
        request.current_session_token = session_token
        return f(*args, **kwargs)
    return decorated_function


# -----------------------------------------------------------------
# 1. POST /api/register
# -----------------------------------------------------------------
@api_bp.route("/register", methods=["POST"])
def register():
    """
    Registers a user's public identity with their Schnorr public key Y.
    Payload: { "username": str, "email": str, "public_key": str }
    """
    try:
        data = request.get_json(force=True, silent=False) or {}
    except Exception:
        return jsonify({"status": "error", "message": "Invalid JSON request body."}), 400

    try:
        assert_privacy_compliance(data)
    except PrivacyViolationError as e:
        return jsonify({"status": "error", "message": str(e)}), 400

    username = data.get("username")
    email = data.get("email")
    public_key = data.get("public_key")

    auth_svc = get_auth_service()
    success, result, message, status_code = auth_svc.register_user(
        username=username,
        email=email,
        public_key_hex=public_key
    )

    if not success:
        return jsonify({"status": "error", "message": message}), status_code

    return jsonify({
        "status": "success",
        "message": message,
        "user": {
            "id": result["id"],
            "username": result["username"],
            "email": result["email"],
            "created_at": result["created_at"]
        }
    }), status_code


# -----------------------------------------------------------------
# 2. POST /api/challenge
# -----------------------------------------------------------------
@api_bp.route("/challenge", methods=["POST"])
def challenge():
    """
    Issues a fresh, cryptographically secure challenge nonce bound to the user.
    Payload: { "username": str, "session_id": Optional[str] }
    """
    try:
        data = request.get_json(force=True, silent=False) or {}
    except Exception:
        return jsonify({"status": "error", "message": "Invalid JSON request body."}), 400

    try:
        assert_privacy_compliance(data)
    except PrivacyViolationError as e:
        return jsonify({"status": "error", "message": str(e)}), 400

    username = data.get("username")
    session_id = data.get("session_id")

    auth_svc = get_auth_service()
    success, result, message, status_code = auth_svc.issue_challenge(
        username=username,
        session_id=session_id
    )

    if not success:
        return jsonify({"status": "error", "message": message}), status_code

    return jsonify({
        "status": "success",
        "message": message,
        "challenge": result
    }), status_code


# -----------------------------------------------------------------
# 3. POST /api/authenticate
# -----------------------------------------------------------------
@api_bp.route("/authenticate", methods=["POST"])
def authenticate():
    """
    Verifies a Schnorr Zero-Knowledge Proof and issues an authenticated session.
    Payload: {
        "username": str,
        "challenge_id": str,
        "commitment_R": str|int,
        "response_s": str|int,
        "session_id": Optional[str]
    }
    """
    try:
        data = request.get_json(force=True, silent=False) or {}
    except Exception:
        return jsonify({"status": "error", "message": "Invalid JSON request body."}), 400

    try:
        assert_privacy_compliance(data)
    except PrivacyViolationError as e:
        return jsonify({"status": "error", "message": str(e)}), 400

    username = data.get("username")
    challenge_id = data.get("challenge_id")
    commitment_R = data.get("commitment_R")
    response_s = data.get("response_s")
    session_id = data.get("session_id")

    auth_svc = get_auth_service()
    success, result, message, status_code = auth_svc.authenticate_user(
        username=username,
        challenge_id=challenge_id,
        commitment_R=commitment_R,
        response_s=response_s,
        session_id=session_id
    )

    if not success:
        return jsonify({"status": "error", "message": message}), status_code

    session_token = result["session_token"]
    resp = make_response(jsonify({
        "status": "success",
        "message": message,
        "user": result["user"],
        **({} if request.headers.get("Origin") else {"session_token": session_token}),
        "reference": hashlib.sha256(session_token.encode()).hexdigest(),
        "expires_at": result["expires_at"]
    }), status_code)

    # Set secure HTTP-Only session cookie
    is_secure = current_app.config.get("SESSION_COOKIE_SECURE", False)
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_token,
        httponly=True,
        samesite="Strict",
        secure=is_secure,
        path="/"
    )
    return resp


# -----------------------------------------------------------------
# 4. POST /api/logout
# -----------------------------------------------------------------
@api_bp.route("/logout", methods=["POST"])
def logout():
    """
    Revokes active session and clears the HTTP-only session cookie.
    """
    if request.cookies.get(SESSION_COOKIE_NAME) and request.headers.get("Origin") and not request.is_json:
        return jsonify(status="error", message="JSON required."), 415
    session_token = extract_session_token()
    if session_token:
        session_mgr = current_app.config["SESSION_MANAGER"]
        session_mgr.revoke_session(session_token)

    resp = make_response(jsonify({
        "status": "success",
        "message": "Logged out successfully. Session revoked."
    }), 200)

    # Clear cookie
    resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return resp


# -----------------------------------------------------------------
# 5. GET /api/dashboard
# -----------------------------------------------------------------
@api_bp.route("/dashboard", methods=["GET"])
@require_authenticated_session
def dashboard():
    """
    Protected dashboard endpoint; returns authenticated user profile and audit trail.
    Requires active session cookie or Bearer token.
    """
    user = request.current_user
    db_mgr = current_app.config["DB_MANAGER"]

    # Fetch recent audit logs for this user
    audit_logs = db_mgr.get_user_audit_logs(user_id=user["id"], limit=10)

    # Mask public key for display
    pk_raw = user.get("public_key", "")
    pk_masked = f"{pk_raw[:12]}...{pk_raw[-12:]}" if len(pk_raw) > 24 else pk_raw

    return jsonify({
        "status": "success",
        "user": {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"],
            "public_key_preview": pk_masked,
            "created_at": user["created_at"]
        },
        "session": {
            "method": db_mgr.get_session_by_id(request.current_session_token)["auth_method"],
            "reference": hashlib.sha256(request.current_session_token.encode()).hexdigest(),
            "is_authenticated": True
        },
        "recent_audit_logs": audit_logs
    }), 200


# -----------------------------------------------------------------
# 6. GET /api/benchmark-results
# -----------------------------------------------------------------
@api_bp.route("/benchmark-results", methods=["GET"])
def benchmark_results():
    """
    Returns empirical evaluation benchmark metrics measured from CMU dataset.
    Never exposes raw biometric samples or private keys.
    """
    import json
    from pathlib import Path
    benchmark_file = Path(__file__).resolve().parent.parent / "frontend" / "data" / "benchmark_results.json"
    if benchmark_file.exists():
        with open(benchmark_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return jsonify({"status": "success", "benchmark": data}), 200
    return jsonify({"status": "error", "message": "Benchmark results not found"}), 404

@api_bp.post("/session/restrict")
@require_authenticated_session
def restrict_session():
    """The client may revoke only its current session, without uploading measurements."""
    data = request.get_json(silent=True)
    reference = hashlib.sha256(request.current_session_token.encode()).hexdigest()
    if data != {"reference": reference}:
        return jsonify(message="Session changed."), 409
    current_app.config["SESSION_MANAGER"].revoke_session(request.current_session_token)
    current_app.config["DB_MANAGER"].log_event("WORKSPACE_LOCK", "REVOKED", request.current_user["id"])
    response = jsonify(status="success")
    response.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return response
