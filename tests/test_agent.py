import json

from fastapi.testclient import TestClient

from nvda.api import create_app

CONTRACT = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
            "status", "direction", "probability_up", "model_version", "model_sha256", "trained_through",
            "data_sha256", "drift_detected", "reason_code"}


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_prediction_contract_and_no_duplicate_after_restart(make_env):
    market, app, cfg, new_agent = make_env(shift_at=99, bad_at=99)
    agent = new_agent()
    agent.bootstrap()
    app.state.control["event"] = 1
    agent.tick()
    agent.tick()
    new_agent().tick()  # restart
    assert len(market.receipts) == 1
    assert len(lines(cfg.evidence_path / "predictions.jsonl")) == 1
    payload = next(iter(market.receipts.values()))[0]
    assert set(payload) == CONTRACT and payload["status"] == "PREDICTED"
    assert payload["direction"] == ("UP" if payload["probability_up"] > 0.5 else "DOWN")
    assert payload["trained_through"] <= payload["as_of"] < payload["target_date"]


def test_transport_failure_retries_identical_payload(make_env):
    market, app, cfg, new_agent = make_env(shift_at=99, bad_at=99)
    agent = new_agent()
    agent.bootstrap()
    real, calls = agent.client.post, []

    class Flaky:
        session, bars = agent.client.session, agent.client.bars

        def post(self, path, payload):
            calls.append(dict(payload))
            return (None, None, "ConnectError", None) if len(calls) == 1 else real(path, payload)

    agent.client = Flaky()
    app.state.control["event"] = 1
    agent.tick()
    assert len(calls) == 2 and calls[0] == calls[1] and len(market.receipts) == 1


def test_full_replay_abstains_on_bad_data_retrains_and_delivers_evidence(make_env):
    market, app, cfg, new_agent = make_env(events=25, shift_at=5, bad_at=15)
    agent = new_agent()
    agent.bootstrap()
    for n in range(0, 27):
        app.state.control["event"] = n
        agent.tick()
    agent.evidence.flush(agent.client, limit=10_000)
    payloads = {key[1]: value[0] for key, value in market.receipts.items()}
    assert len(payloads) == 25
    assert payloads["evt-0015"]["reason_code"] == "INVALID_DATA"
    assert payloads["evt-0015"]["probability_up"] is None
    assert payloads["evt-0016"]["status"] == "PREDICTED"  # repaired snapshot
    actions = {p["action"] for p, _ in market.evidence.values()}
    assert {"DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK"} <= actions
    assert actions & {"PROMOTE", "REJECT"}
    assert not agent.evidence.pending()
    assert "mock-token" not in (cfg.evidence_path / "agent_events.jsonl").read_text()


def test_student_endpoints(make_env):
    market, app, cfg, new_agent = make_env()
    agent = new_agent()
    api = TestClient(create_app(cfg, agent, start=False))
    assert api.get("/health").json() == {"status": "ok", "roll_no": "00X-0001"}
    assert api.get("/ready").status_code == 503
    assert api.get("/prediction/latest").status_code == 404
    assert api.get("/agent/status").json()["last_event_id"] is None
    agent.bootstrap()
    assert api.get("/ready").json() == {"ready": True, "model_version": "nvda-v1"}
    text = api.get("/metrics").text
    for name in ("nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                 "nvda_model_retrains_total", "nvda_prediction_latency_seconds",
                 "nvda_submission_failures_total"):
        assert name in text
