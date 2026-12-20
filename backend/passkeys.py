"""Device-verified WebAuthn credentials for the localhost demo."""
import hashlib
import json
import secrets
import sqlite3
import time
from datetime import datetime

from flask import Blueprint, abort, current_app, jsonify, request
from webauthn import (generate_authentication_options, generate_registration_options,
                      options_to_json, verify_authentication_response, verify_registration_response)
from webauthn.helpers import base64url_to_bytes
from webauthn.helpers.exceptions import WebAuthnException
from webauthn.helpers.structs import (AuthenticatorSelectionCriteria, PublicKeyCredentialDescriptor,
                                      ResidentKeyRequirement, UserVerificationRequirement)
from backend.routes import extract_session_token
from backend.session_manager import SESSION_COOKIE_NAME

passkey_api = Blueprint("passkeys", __name__, url_prefix="/api/passkeys")
ORIGIN = "http://localhost:8080"
RP = "localhost"
UV = UserVerificationRequirement.REQUIRED


@passkey_api.before_request
def require_local_origin():
    if request.method == "POST" and request.headers.get("Origin") != ORIGIN:
        return jsonify(message="Use http://localhost:8080 for passkeys."), 403


def recent_session():
    token = extract_session_token()
    valid, user, _ = current_app.config["SESSION_MANAGER"].validate_session(token)
    if not valid:
        abort(401)
    row = current_app.config["DB_MANAGER"].get_session_by_id(token)
    if time.time() - datetime.fromisoformat(row["created_at"]).timestamp() > 300:
        abort(401)
    return user, hashlib.sha256(token.encode()).hexdigest()


@passkey_api.post("/<purpose>/options")
def begin(purpose):
    db = current_app.config["DB_MANAGER"]
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        abort(400)
    ref = None
    if purpose == "register":
        user, ref = recent_session()
    elif purpose == "login" and isinstance(data.get("username"), str):
        user = db.get_user_by_username(data["username"])
        if not user:
            return jsonify(message="No passkey available for this account."), 400
    else:
        abort(400)
    with db.get_connection() as conn:
        keys = [PublicKeyCredentialDescriptor(id=row[0]) for row in conn.execute(
            "SELECT credential_id FROM passkeys WHERE user_id=?", (user["id"],))]
        if purpose == "register":
            options = generate_registration_options(
                rp_id=RP, rp_name="ZeroAuth", user_name=user["username"],
                user_id=hashlib.sha256(("ZeroAuth:" + str(user["id"])).encode()).digest(),
                exclude_credentials=keys, authenticator_selection=AuthenticatorSelectionCriteria(
                    resident_key=ResidentKeyRequirement.REQUIRED, user_verification=UV))
        else:
            if not keys:
                return jsonify(message="No passkey available for this account."), 400
            options = generate_authentication_options(rp_id=RP, allow_credentials=keys, user_verification=UV)
        rid = secrets.token_urlsafe(32)
        conn.execute("DELETE FROM passkey_requests WHERE expires <= ?", (time.time(),))
        conn.execute("INSERT INTO passkey_requests VALUES (?,?,?,?,?,?)",
                     (rid, user["id"], purpose, options.challenge, ref, time.time() + 90))
    return jsonify(id=rid, options=json.loads(options_to_json(options)))


@passkey_api.post("/<purpose>/finish")
def finish(purpose):
    data = request.get_json(silent=True)
    if (not isinstance(data, dict) or not isinstance(data.get("id"), str)
            or not isinstance(data.get("credential"), dict)):
        abort(400)
    db = current_app.config["DB_MANAGER"]
    with db.get_connection() as conn:
        row = conn.execute("DELETE FROM passkey_requests WHERE id=? AND purpose=? RETURNING *",
                           (data["id"], purpose)).fetchone()
    if not row or row["expires"] <= time.time():
        return jsonify(message="Request expired. Try again."), 400
    uid = row["user_id"]
    credential = data["credential"]
    params = dict(credential=credential, expected_rp_id=RP, expected_origin=ORIGIN,
                  expected_challenge=row["challenge"], require_user_verification=True)
    try:
        if purpose == "register":
            user, ref = recent_session()
            if uid != user["id"] or ref != row["session_ref"]:
                abort(403)
            verified = verify_registration_response(**params)
            with db.get_connection() as conn:
                conn.execute("INSERT INTO passkeys VALUES (?,?,?,?)",
                             (verified.credential_id, uid, verified.credential_public_key, verified.sign_count))
            db.log_event("PASSKEY_ADDED", "SUCCESS", uid)
            return jsonify(status="success")
        cid = base64url_to_bytes(credential["id"])
        with db.get_connection() as conn:
            key = conn.execute("SELECT * FROM passkeys WHERE user_id=? AND credential_id=?",
                               (uid, cid)).fetchone()
            if not key:
                abort(401)
            result = verify_authentication_response(**params, credential_public_key=key["public_key"],
                                                    credential_current_sign_count=key["sign_count"])
            changed = conn.execute("UPDATE passkeys SET sign_count=? WHERE credential_id=? AND sign_count=?",
                                   (result.new_sign_count, cid, key["sign_count"]))
            if changed.rowcount != 1:
                abort(401)
    except (WebAuthnException, ValueError, TypeError, KeyError, sqlite3.IntegrityError):
        return jsonify(message="Passkey verification failed."), 400
    token, _ = current_app.config["SESSION_MANAGER"].create_session(uid, method="Passkey")
    db.log_event("PASSKEY_LOGIN", "SUCCESS", uid)
    response = jsonify(status="success")
    response.set_cookie(SESSION_COOKIE_NAME, token, httponly=True, samesite="Strict",
                        secure=current_app.config["SESSION_COOKIE_SECURE"])
    return response
