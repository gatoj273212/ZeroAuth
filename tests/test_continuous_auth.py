from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path

import pytest

from backend.app import create_app
from backend.session_manager import SESSION_COOKIE_NAME
from local_agent.agent_api import create_agent_app
from local_agent.key_storage import SecureKeyStore
from local_agent.local_authentication import LocalAuthPipeline
from ml.continuous_auth import assess_window, validate_window

ORIGIN = {"Origin": "http://localhost:8080"}
SAMPLE = dict(mean_dwell_time=.09, std_dwell_time=.02,
              mean_key_pair_timing=.17, mean_flight_time=.08)


def test_explanations_and_risk():
    baseline = SimpleNamespace(means=SAMPLE, stds=dict.fromkeys(SAMPLE, .001))
    low = assess_window(SAMPLE, baseline, 1, 1, "STABLE")
    assert low["risk"] == 0
    changed = {k: v + .2 for k, v in SAMPLE.items()}
    high = assess_window(changed, baseline, 0, -1, "SUSPICIOUS")
    assert high["risk"] == 100
    assert sum(t["points"] for t in high["timings"]) == 80
    for value in [float("nan"), "text", None, True, -1]:
        with pytest.raises(ValueError):
            validate_window(dict(SAMPLE, mean_dwell_time=value), SAMPLE)


def test_read_only_monitor_and_recovery():
    with TemporaryDirectory() as folder:
        check_local_assessment(Path(folder))


def check_local_assessment(tmp_path):
    store = SecureKeyStore(storage_dir=tmp_path / "keys", use_dpapi=False)
    pipe = LocalAuthPipeline(tmp_path / "models", tmp_path / "profiles", store)
    samples = [{k: v + i * .001 for k, v in SAMPLE.items()} for i in range(10)]
    pipe.enroll_user("testuser", samples)
    with pytest.raises(ValueError, match="Already enrolled"):
        pipe.enroll_user("testuser", samples)
    client = create_agent_app(pipe).test_client()
    data = {"user_id": "testuser", "features": SAMPLE}
    response = client.post("/local/assess", json=data, headers=ORIGIN)
    assert response.status_code == 200, response.data
    assert "auth_ticket" not in response.json and not pipe.active_tickets
    assert response.json["risk"] <= 20
    for bad in [dict(data, text="hello"), dict(data, features={}), dict(data, features=[1])]:
        assert client.post("/local/assess", json=bad).status_code == 400
    assert client.post("/local/assess", json=data, headers={"Origin": "https://invalid.example"}).status_code == 403
    rejected = pipe.apply_trusted_adaptation("testuser", SAMPLE, "RECOVERY_KEY", "unregistered")
    assert not rejected["adapted"]


@pytest.fixture
def signed_in():
    app = create_app({"TESTING": True, "DATABASE_PATH": ":memory:"})
    uid = app.config["DB_MANAGER"].create_user("dev", "dev@example.org", "abc")
    token, _ = app.config["SESSION_MANAGER"].create_session(uid)
    client = app.test_client()
    client.set_cookie(SESSION_COOKIE_NAME, token)
    return client


def test_restrict_only_current_session(signed_in):
    client = signed_in
    ref = client.get("/api/dashboard").json["session"]["reference"]
    path = "/api/session/restrict"
    assert client.post(path, json={"reference": "other"}).status_code == 409
    assert client.post(path, json={"reference": ref, "features": SAMPLE}).status_code == 409
    assert client.post(path, json={"reference": ref}, headers=ORIGIN).status_code == 200
    assert client.get("/api/dashboard").status_code == 401


def test_passkey_request_is_single_use_and_bound_to_session(signed_in):
    start = "/api/passkeys/register/options"
    assert signed_in.post(start, json={}).status_code == 403
    options = signed_in.post(start, json={}, headers=ORIGIN).json
    assert options["options"]["authenticatorSelection"]["userVerification"] == "required"
    signed_in.post("/api/logout", json={})
    assert signed_in.post(start, json={}, headers=ORIGIN).status_code == 401
    finish = "/api/passkeys/register/finish"
    body = {"id": options["id"], "credential": {}}
    assert signed_in.post(finish, json=body, headers=ORIGIN).status_code == 401
    assert signed_in.post(finish, json=body, headers=ORIGIN).status_code == 400
