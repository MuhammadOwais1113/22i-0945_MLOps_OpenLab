import time

from fastapi.testclient import TestClient
from mock_server import SESSION, TOKEN
from nvda.console import create_console

from conftest import Client

CODE = "test-access-code"
BODY = {"market_url": "https://market.test", "session_id": SESSION, "token": TOKEN}
HEAD = {"X-Access-Code": CODE}


def build(make_env, tmp_path, code=CODE):
    market, app, cfg, new_agent = make_env()
    env = {"ROLL_NO": "00X-0001", "CONSOLE_CODE": code, "DATASET_PATH": str(cfg.dataset_path),
           "STATE_PATH": str(tmp_path / "state"), "EVIDENCE_PATH": str(tmp_path / "evidence")}
    web = create_console(env, make_client=lambda url, token: Client(app),
                         make_agent=lambda c, client: new_agent(client=client))
    return TestClient(web)


def test_console_requires_access_code_and_https(make_env, tmp_path):
    web = build(make_env, tmp_path)
    assert web.get("/").status_code == 200
    assert web.get("/api/status").status_code == 401
    assert web.post("/api/start", json=BODY, headers={"X-Access-Code": "wrong"}).status_code == 401
    assert web.post("/api/start", json={**BODY, "market_url": "http://x"}, headers=HEAD).status_code == 422
    assert web.post("/api/start", json={**BODY, "session_id": "other"}, headers=HEAD).status_code == 422


def test_console_is_disabled_without_a_strong_code(make_env, tmp_path):
    web = build(make_env, tmp_path, code="")
    assert web.post("/api/start", json=BODY, headers=HEAD).status_code == 503


def test_console_starts_one_replay_and_never_stores_the_token(make_env, tmp_path):
    web = build(make_env, tmp_path)
    assert web.post("/api/start", json=BODY, headers=HEAD).status_code == 200
    assert web.post("/api/start", json=BODY, headers=HEAD).status_code == 409
    for _ in range(100):
        status = web.get("/api/status", headers=HEAD).json()
        if status.get("state") == "WAITING":
            break
        time.sleep(0.1)
    assert status["running"] and status["state"] == "WAITING"
    assert TOKEN not in str(status)
    assert web.post("/api/stop", headers=HEAD).json()["message"] == "Stopped."
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert TOKEN.encode() not in path.read_bytes()
