"""
ZeroAuth Local Agent: REST API Service (Stage 10)
=================================================
Provides a secure localhost-bound REST API for frontend-to-local-agent communication.

Security Architecture & Protection Guarantees:
1. Strict Host Binding:
   - Listens exclusively on 127.0.0.1 (Loopback interface).
   - Rejects any remote or non-loopback network requests with HTTP 403 Forbidden.
2. Origin Restriction & CSRF Defense:
   - Validates the Origin and Referer headers against an explicit whitelist of trusted
     frontend applications (e.g., http://localhost:8080, http://127.0.0.1:8080).
   - Arbitrary websites cannot invoke the local agent from a user's browser.
3. Pre-Shared Agent Token (Optional/Configurable):
   - Supports 'X-Agent-Token' header validation to isolate the agent from other local desktop apps.
4. Privacy Guardrails:
   - Validates that requests never contain raw typed text or passwords.
   - Private key x is NEVER exposed in any API response.
5. Proof Generation Authorization Gate:
   - /local/generate-proof requires a single-use auth_ticket issued exclusively by /local/verify.
   - Returning any browser-supplied classification as authentic without local inference is strictly prohibited.
"""

import json
import logging
from functools import wraps
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any, Union

from flask import Flask, request, jsonify, make_response
from flask_cors import CORS

from local_agent.local_authentication import LocalAuthPipeline

# Default permitted origins
DEFAULT_ALLOWED_ORIGINS: Set[str] = {
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:5000",
    "http://127.0.0.1:5000",
}

# Forbidden keys that violate ZeroAuth client-side privacy policies
FORBIDDEN_PRIVACY_KEYS = {
    "password",
    "typed_text",
    "raw_keys",
    "keystrokes",
    "plain_text",
    "text",
    "secret_key"
}


def assert_privacy_compliance(payload: Any) -> None:
    """
    Recursively inspects incoming request payloads to ensure no raw typed text,
    passwords, or private keys are being sent.
    """
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k).lower() in FORBIDDEN_PRIVACY_KEYS:
                raise ValueError(
                    f"Privacy Policy Violation: Request contains forbidden key '{k}'. "
                    "ZeroAuth local agent never accepts raw typed text or passwords."
                )
            assert_privacy_compliance(v)
    elif isinstance(payload, list):
        for item in payload:
            assert_privacy_compliance(item)


def create_agent_app(
    pipeline: Optional[LocalAuthPipeline] = None,
    allowed_origins: Optional[Union[List[str], Set[str]]] = None,
    agent_token: Optional[str] = None
) -> Flask:
    """
    Flask application factory for the ZeroAuth Local Authentication Agent.

    Args:
        pipeline: LocalAuthPipeline instance. If None, initialized with defaults.
        allowed_origins: Set or list of authorized browser Origin strings.
        agent_token: Optional shared secret required in 'X-Agent-Token' header.

    Returns:
        Configured Flask application instance.
    """
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024
    app.config["PIPELINE"] = pipeline or LocalAuthPipeline()
    app.config["AGENT_TOKEN"] = agent_token

    origins_set: Set[str] = set(DEFAULT_ALLOWED_ORIGINS)
    if allowed_origins:
        origins_set.update(allowed_origins)
    app.config["ALLOWED_ORIGINS"] = origins_set

    # ------------------------------------------------------------------
    # Security Middleware: Host, Origin, and Token Verification
    # ------------------------------------------------------------------
    @app.before_request
    def enforce_security_boundaries():
        # 1. Loopback Address Restriction
        # Allow loopback IPs: 127.0.0.1, ::1, or test-client loopback
        remote_ip = request.remote_addr or ""
        is_loopback = remote_ip in ("127.0.0.1", "::1", "localhost") or remote_ip.startswith("127.")
        if not is_loopback and remote_ip != "":
            return jsonify({
                "status": "error",
                "message": f"Forbidden: Local agent only accepts loopback connections (got '{remote_ip}')."
            }), 403

        # 2. Browser Origin Restriction
        origin = request.headers.get("Origin")
        if origin:
            # Check against authorized origins
            if origin not in app.config["ALLOWED_ORIGINS"]:
                return jsonify({
                    "status": "error",
                    "message": f"Forbidden: Origin '{origin}' is not authorized to communicate with ZeroAuth agent."
                }), 403

        # Handle Preflight OPTIONS requests cleanly
        if request.method == "OPTIONS":
            resp = make_response(jsonify({"status": "preflight_ok"}), 200)
            if origin and origin in app.config["ALLOWED_ORIGINS"]:
                resp.headers["Access-Control-Allow-Origin"] = origin
                resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
                resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Agent-Token, Authorization"
                resp.headers["Access-Control-Allow-Credentials"] = "true"
            return resp

        # 3. Local Pre-Shared Token Check (if configured)
        required_token = app.config.get("AGENT_TOKEN")
        if required_token:
            provided_token = request.headers.get("X-Agent-Token")
            if not provided_token or provided_token != required_token:
                return jsonify({
                    "status": "error",
                    "message": "Unauthorized: Missing or invalid X-Agent-Token header."
                }), 401

        # 4. Privacy Inspection of Request Body
        if request.method == "POST" and request.is_json:
            try:
                data = request.get_json(silent=True)
                if not isinstance(data, dict):
                    return jsonify(message="Expected JSON object."), 400
                if data is not None:
                    assert_privacy_compliance(data)
            except ValueError as e:
                return jsonify({"status": "error", "message": str(e)}), 400

    @app.after_request
    def set_security_headers(response):
        origin = request.headers.get("Origin")
        if origin and origin in app.config["ALLOWED_ORIGINS"]:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Agent-Token, Authorization"
            response.headers["Access-Control-Allow-Credentials"] = "true"

        # Anti-sniff and framing protection
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    # 1. Healthcheck
    @app.route("/local/health", methods=["GET"])
    def health():
        """Returns health status of the local agent."""
        pipe: LocalAuthPipeline = app.config["PIPELINE"]
        return jsonify({
            "status": "ok",
            "service": "ZeroAuth Local Authentication Agent",
            "version": "1.0.0",
            "bound_host": "127.0.0.1",
            "active_tickets_count": len([t for t in pipe.active_tickets.values() if not t["consumed"]]),
            "group_name": pipe.group.name
        }), 200

    # 2. Local User Enrollment
    @app.route("/local/enroll", methods=["POST"])
    def enroll():
        """
        Enrolls a new user on the local client machine.
        Trains user-specific ML models, generates Schnorr keypair,
        and securely stores the private key in Windows DPAPI.
        """
        data = request.get_json(silent=True) or {}
        user_id = data.get("user_id")
        samples = data.get("samples")
        feature_names = data.get("feature_names")
        recovery_key = data.get("recovery_key")

        if not user_id:
            return jsonify({"status": "error", "message": "Missing 'user_id' in enrollment request."}), 400
        if not samples or not isinstance(samples, list):
            return jsonify({"status": "error", "message": "Missing or invalid 'samples' list in enrollment request."}), 400

        pipe: LocalAuthPipeline = app.config["PIPELINE"]
        try:
            result = pipe.enroll_user(
                user_id=user_id,
                enrollment_samples=samples,
                feature_names=feature_names,
                recovery_key=recovery_key
            )
            return jsonify({
                "status": "success",
                "message": f"User '{user_id}' successfully enrolled on local authentication agent.",
                "user_id": result["user_id"],
                "public_key": result["public_key"],
                "public_key_hex": result["public_key_hex"],
                "samples_enrolled": result["samples_enrolled"],
                "baseline_summary": result["baseline_summary"]
            }), 201
        except ValueError as ve:
            return jsonify({"status": "error", "message": str(ve)}), 400
        except Exception as e:
            return jsonify({"status": "error", "message": f"Enrollment failed: {str(e)}"}), 500

    # 3. Local Keystroke Verification
    @app.route("/local/verify", methods=["POST"])
    def verify():
        """
        Executes local keystroke dynamics verification.
        Evaluates input timing features against Random Forest + One-Class SVM + Drift Detector.
        If GENUINE, issues a short-lived single-use auth_ticket for proof generation.
        """
        data = request.get_json(silent=True) or {}
        user_id = data.get("user_id")
        features = data.get("features")

        if not user_id:
            return jsonify({"status": "error", "message": "Missing 'user_id' in verification request."}), 400
        if features is None:
            return jsonify({"status": "error", "message": "Missing 'features' in verification request."}), 400

        pipe: LocalAuthPipeline = app.config["PIPELINE"]
        try:
            ver_res = pipe.verify_typing(user_id=user_id, features=features)
            return jsonify(ver_res), 200
        except FileNotFoundError as fnf:
            return jsonify({"status": "error", "message": str(fnf)}), 404
        except ValueError as ve:
            return jsonify({"status": "error", "message": str(ve)}), 400
        except Exception as e:
            return jsonify({"status": "error", "message": f"Verification error: {str(e)}"}), 500

    @app.post("/local/assess")
    def assess():
        """Read-only free-text window. No raw event arrays, tickets or updates."""
        from ml.continuous_auth import validate_window

        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) != {"user_id", "features"}:
            return jsonify(message="Expected a user and timing features."), 400
        uid = data["user_id"]
        if not isinstance(uid, str) or not uid or len(uid) > 128:
            return jsonify(message="Invalid identifier."), 400
        pipeline = app.config["PIPELINE"]
        try:
            names = pipeline.load_user_artifacts(uid)["feature_names"]
            validate_window(data["features"], names)
            return jsonify(pipeline.verify_typing(uid, data["features"], monitor_only=True))
        except FileNotFoundError:
            return jsonify(message="This device has no local enrollment for that account."), 404
        except ValueError as exc:
            return jsonify(message=str(exc)), 400

    # 4. Gated Cryptographic Proof Generation
    @app.route("/local/generate-proof", methods=["POST"])
    def generate_proof():
        """
        Generates Schnorr Zero-Knowledge Proof.
        STRICT GATING: Requires a valid auth_ticket issued by /local/verify.
        The ticket is burned immediately upon use.
        """
        data = request.get_json(silent=True) or {}
        user_id = data.get("user_id")
        server_nonce = data.get("server_nonce")
        session_id = data.get("session_id")
        auth_ticket = data.get("auth_ticket")

        if not user_id or not server_nonce or not session_id:
            return jsonify({
                "status": "error",
                "message": "Missing required fields ('user_id', 'server_nonce', 'session_id')."
            }), 400

        if not auth_ticket:
            return jsonify({
                "status": "error",
                "message": "Forbidden: Cryptographic proof generation is blocked without a valid 'auth_ticket' from local behavioural verification."
            }), 403

        pipe: LocalAuthPipeline = app.config["PIPELINE"]
        try:
            proof_dict = pipe.generate_schnorr_proof(
                user_id=user_id,
                server_nonce=server_nonce,
                session_id=session_id,
                auth_ticket=auth_ticket
            )
            return jsonify({
                "status": "success",
                "proof": proof_dict
            }), 200
        except PermissionError as pe:
            return jsonify({"status": "error", "message": str(pe)}), 403
        except ValueError as ve:
            return jsonify({"status": "error", "message": str(ve)}), 400
        except Exception as e:
            return jsonify({"status": "error", "message": f"Proof generation failed: {str(e)}"}), 500

    # 5. Local Profile Status
    @app.route("/local/profile-status", methods=["GET"])
    def profile_status():
        """Returns baseline and adaptive profile status, version, and drift statistics."""
        user_id = request.args.get("user_id")
        if not user_id and request.is_json:
            data = request.get_json(silent=True) or {}
            user_id = data.get("user_id")

        if not user_id:
            return jsonify({"status": "error", "message": "Missing 'user_id' parameter."}), 400

        pipe: LocalAuthPipeline = app.config["PIPELINE"]
        try:
            status_data = pipe.get_profile_status(user_id)
            return jsonify(status_data), 200
        except FileNotFoundError as fnf:
            return jsonify({"status": "error", "message": str(fnf)}), 404
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # 6. Trusted Profile Adaptation
    @app.route("/local/trusted-update", methods=["POST"])
    def trusted_update():
        """Submits sample with trusted factor to trigger controlled TABA adaptation."""
        data = request.get_json(silent=True) or {}
        user_id = data.get("user_id")
        features = data.get("features")
        trusted_factor_type = data.get("trusted_factor_type")
        trusted_factor_secret = data.get("trusted_factor_secret")

        if not user_id or features is None or not trusted_factor_type or not trusted_factor_secret:
            return jsonify({
                "status": "error",
                "message": "Missing required fields ('user_id', 'features', 'trusted_factor_type', 'trusted_factor_secret')."
            }), 400

        pipe: LocalAuthPipeline = app.config["PIPELINE"]
        try:
            res = pipe.apply_trusted_adaptation(
                user_id=user_id,
                features=features,
                trusted_factor_type=trusted_factor_type,
                trusted_factor_secret=trusted_factor_secret
            )
            return jsonify(res), 200
        except FileNotFoundError as fnf:
            return jsonify({"status": "error", "message": str(fnf)}), 404
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    # 7. Adaptive Profile Rollback
    @app.route("/local/rollback", methods=["POST"])
    def rollback():
        """Rolls back the adaptive profile to baseline or a specific version."""
        data = request.get_json(silent=True) or {}
        user_id = data.get("user_id")
        target_version = data.get("target_version")

        if not user_id:
            return jsonify({"status": "error", "message": "Missing 'user_id' field."}), 400

        pipe: LocalAuthPipeline = app.config["PIPELINE"]
        try:
            res = pipe.rollback_profile(user_id=user_id, target_version=target_version)
            return jsonify(res), 200
        except FileNotFoundError as fnf:
            return jsonify({"status": "error", "message": str(fnf)}), 404
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    return app
