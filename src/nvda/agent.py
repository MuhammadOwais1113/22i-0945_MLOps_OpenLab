"""Operational agent: observes events and chooses fetch/validate/drift/predict/submit/retrain."""
import datetime as dt
import logging
import re
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from . import drift as drift_mod
from .data import COLUMNS, canonical_sha256, load_dataset, validate_bars
from .evidence import Evidence
from .features import MIN_ROWS
from .model import PROB_BOUNDS, InsufficientData, Registry, mlflow_tracker, predict_latest
from .storage import append_jsonl, now_utc, read_json, write_json

log = logging.getLogger("nvda.agent")


def _safe(text):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))[:100]


class Agent:
    def __init__(self, cfg, metrics, client=None, tracker=None, sleep=time.sleep, background=True):
        self.cfg, self.metrics, self.client = cfg, metrics, client
        self.state_dir = Path(cfg.state_path)
        self.decisions = self.state_dir / "decisions"
        self.decisions.mkdir(parents=True, exist_ok=True)
        self.registry = Registry(cfg.state_path)
        self.evidence = Evidence(cfg)
        self.tracker = tracker if tracker is not None else mlflow_tracker(cfg.mlflow_path)
        self.sleep, self.background = sleep, background
        self.stop = threading.Event()
        self.retrain_thread = None
        self.lock = threading.Lock()
        self.memory = read_json(self.state_dir / "agent.json", {
            "active_alerts": [], "pending_retrain": None, "last_event_id": None, "state": "STARTING",
            "last_action": None, "drift_detected": False, "last_receipt_id": None,
            "latest_prediction": None, "finished": None})

    # ---------- small helpers ----------
    def remember(self, **changes):
        with self.lock:
            self.memory.update(changes)
            write_json(self.state_dir / "agent.json", self.memory)

    def model(self):
        bundle = self.registry.load_active()
        self.metrics.set_model(bundle["version"] if bundle else None)
        return bundle

    def log_action(self, action, outcome, session_id=None, event_id=None, details=None, model_version=None):
        self.remember(last_action=action)
        if model_version is None:
            model_version = self.registry.read()["active"]
        log.info("%s %s event=%s", action, outcome, event_id)
        return self.evidence.record(action, outcome, session_id=session_id, event_id=event_id,
                                    model_version=model_version, details=details)

    # ---------- history ----------
    def history(self) -> pd.DataFrame:
        path = self.state_dir / "history.csv"
        if path.is_file():
            return pd.read_csv(path)
        return load_dataset(self.cfg.dataset_path, self.state_dir)

    def merge_history(self, valid: pd.DataFrame, bars, as_of=None) -> pd.DataFrame:
        """The latest snapshot is authoritative for the dates it covers; older valid rows are kept."""
        dates = [b["date"] for b in bars if isinstance(b, dict) and isinstance(b.get("date"), str)
                 and re.match(r"^\d{4}-\d{2}-\d{2}$", b["date"])]
        old = self.history()
        if dates:
            old = old[old["date"] < min(dates)]
        merged = pd.concat([old, valid], ignore_index=True) if len(valid) else old
        if as_of:
            merged = merged[merged["date"] <= as_of]
        merged = merged[COLUMNS].sort_values("date").reset_index(drop=True)
        tmp = self.state_dir / "history.tmp"
        merged.to_csv(tmp, index=False)
        tmp.replace(self.state_dir / "history.csv")
        return merged

    # ---------- startup ----------
    def bootstrap(self):
        """Ensure a serving model exists (trained offline from the development data)."""
        bundle = self.model()
        if bundle:
            self.remember(state="IDLE")
            return bundle
        df = load_dataset(self.cfg.dataset_path, self.state_dir)
        self.run_training("bootstrap", df, None, None)
        self.remember(state="IDLE")
        return self.model()

    # ---------- drift and retraining ----------
    def matured_outcomes(self, history):
        """Settle accepted forecasts whose target close is now visible and valid."""
        close = dict(zip(history["date"], history["close"]))
        outcomes = []
        for path in self.decisions.glob("*.json"):
            record = read_json(path)
            p = record["payload"]
            if (record["state"] == "ACCEPTED" and p["status"] == "PREDICTED"
                    and p["as_of"] in close and p["target_date"] in close):
                outcomes.append({"target_date": p["target_date"], "probability_up": p["probability_up"],
                                 "label": int(close[p["target_date"]] > close[p["as_of"]]),
                                 "baseline": record["baseline"]})
        outcomes.sort(key=lambda o: o["target_date"])
        if outcomes:
            write_json(self.state_dir / "matured.json", outcomes)
            recent = outcomes[-drift_mod.PERF_WINDOW:]
            for source, key in (("model", "probability_up"), ("baseline", "baseline")):
                self.metrics.matured.labels(source).set(
                    np.mean([(o[key] - o["label"]) ** 2 for o in recent]))
        return outcomes

    def check_drift(self, history, bundle, session_id, event_id):
        result = drift_mod.evaluate(history, bundle["reference"], self.matured_outcomes(history))
        previous = set(self.memory["active_alerts"])
        new = sorted(set(result["alerts"]) - previous)
        self.metrics.drift.set(int(result["detected"]))
        for name, signal in result["signals"].items():
            self.metrics.drift_score.labels(name).set(signal["score"])
        result["new_alerts"] = new
        trigger_id = self.log_action("DRIFT_CHECK", "DETECTED" if result["detected"] else "NOT_DETECTED",
                                     session_id, event_id, result)
        self.remember(active_alerts=result["alerts"], drift_detected=result["detected"])
        if new:
            pending = {"alerts": new, "trigger_evidence_id": trigger_id,
                       "session_id": session_id, "event_id": event_id}
            self.log_action("RETRAIN_REQUESTED", "REQUESTED", session_id, event_id, pending)
            self.remember(pending_retrain=pending)
        return result

    def maybe_retrain(self, history):
        pending = self.memory["pending_retrain"]
        if not pending or (self.retrain_thread and self.retrain_thread.is_alive()):
            return
        args = ("drift:" + ",".join(pending["alerts"]), history.copy(), pending["session_id"],
                pending["event_id"], pending)
        if self.background:
            self.retrain_thread = threading.Thread(target=self.run_training, args=args, daemon=True)
            self.retrain_thread.start()
        else:
            self.run_training(*args)

    def run_training(self, trigger, df, session_id, event_id, pending=None):
        base = {"trigger": trigger, "label_cutoff": str(df["date"].iloc[-1]),
                "trigger_evidence_id": (pending or {}).get("trigger_evidence_id")}
        old = self.registry.load_active()
        try:
            result = self.registry.train(df, trigger, tracker=self.tracker)
        except InsufficientData as exc:  # stays pending and is retried on later events
            if not (pending or {}).get("blocked_logged"):
                self.log_action("TRAIN", "BLOCKED", session_id, event_id, {**base, "reason": str(exc)})
                if pending:
                    self.remember(pending_retrain={**pending, "blocked_logged": True})
            return None
        except Exception as exc:  # noqa: BLE001 - incumbent keeps serving
            self.metrics.retrains.labels("failed").inc()
            self.log_action("TRAIN", "FAILED", session_id, event_id,
                            {**base, "reason": f"{type(exc).__name__}: {exc}"[:500]})
            self.log_action("ERROR", "TRAIN_FAILED", session_id, event_id, base)
            if self.memory["pending_retrain"] == pending:
                self.remember(pending_retrain=None)
            return None
        version = result["version"]
        info = {**base, "candidate": version, "candidate_sha256": result["sha256"],
                "data_sha256": result["data_sha256"], "trained_through": result["trained_through"],
                "mlflow_run_id": result["mlflow_run_id"]}
        self.log_action("TRAIN", "COMPLETED", session_id, event_id, info, version)
        passed = result["gate"]["passed"]
        self.log_action("QUALITY_CHECK", "PASSED" if passed else "FAILED", session_id, event_id,
                        {"candidate_version": version, **result["gate"]}, version)
        serving = self.model()
        change = {"old_model": old["version"] if old else None,
                  "old_sha256": old["sha256"] if old else None, "new_model": version,
                  "new_sha256": result["sha256"], "serving_model": serving["version"] if serving else None,
                  "serving_sha256": serving["sha256"] if serving else None}
        self.log_action("PROMOTE" if passed else "REJECT", "DEPLOYED" if passed else "KEPT_INCUMBENT",
                        session_id, event_id, change)
        if trigger != "bootstrap":
            self.metrics.retrains.labels("promoted" if passed else "rejected").inc()
        if pending and self.memory["pending_retrain"] and \
                self.memory["pending_retrain"]["trigger_evidence_id"] == pending["trigger_evidence_id"]:
            self.remember(pending_retrain=None)
        return result

    # ---------- decision ----------
    def decide(self, session, bars, history, problems, bundle):
        as_of = session["as_of"]
        reason, probability = "OK", None
        recent = set(history["date"].tail(MIN_ROWS))
        window_start = min(recent) if recent else as_of
        unsafe = [p for p in problems if p["date"] >= window_start or p["date"] == "None"]
        latest_ok = len(history) and history["date"].iloc[-1] == as_of
        if unsafe or not latest_ok:
            reason = "INVALID_DATA"
        elif bundle is None:
            reason = "MODEL_UNAVAILABLE"
        elif bundle["trained_through"] > as_of:
            reason = "MODEL_UNAVAILABLE"
        elif len(validate_bars(bars)[0]) < MIN_ROWS:
            reason = "INSUFFICIENT_DATA"
        else:
            try:
                probability = float(np.clip(predict_latest(bundle, history), *PROB_BOUNDS))
            except InsufficientData:
                reason = "INSUFFICIENT_DATA"
            except Exception:  # noqa: BLE001
                log.exception("inference failed")
                reason = "MODEL_UNAVAILABLE"
        predicted = probability is not None
        return {"schema_version": "1.0", "roll_no": self.cfg.roll_no, "session_id": session["session_id"],
                "event_id": session["event_id"], "symbol": "NVDA", "as_of": as_of,
                "target_date": session["next_session"],
                "status": "PREDICTED" if predicted else "ABSTAINED",
                "direction": ("UP" if probability > 0.5 else "DOWN") if predicted else None,
                "probability_up": probability,
                "model_version": bundle["version"] if bundle else None,
                "model_sha256": bundle["sha256"] if bundle else None,
                "trained_through": bundle["trained_through"] if bundle else None,
                "data_sha256": canonical_sha256(bars),
                "drift_detected": bool(self.memory["drift_detected"]), "reason_code": reason}

    def decision_path(self, session_id, event_id):
        return self.decisions / f"{_safe(session_id)}__{_safe(event_id)}.json"

    def archive(self, session, snapshot):
        digest = canonical_sha256(snapshot["bars"]) or "unserialisable"
        name = f"{_safe(session['session_id'])}__{_safe(session['event_id'])}__{digest[:16]}.json"
        path = Path(self.cfg.evidence_path) / "snapshots" / name
        if not path.exists():  # the original received snapshot is never overwritten
            write_json(path, snapshot)
        return str(path)

    def process_event(self, session):
        """Handle one OPEN event exactly once. Returns the decision record, or None to re-poll."""
        sid, eid = session["session_id"], session["event_id"]
        path = self.decision_path(sid, eid)
        record = read_json(path)
        if record:
            if record["state"] == "PENDING":  # restart or timeout: resend the identical envelope
                self.submit(path, record, session.get("deadline_utc"))
            return read_json(path)
        started = time.monotonic()
        self.remember(state="PROCESSING")
        snapshot = self.client.bars(self.cfg.bars_limit)
        if (snapshot.get("session_id"), snapshot.get("event_id"), snapshot.get("as_of")) != \
                (sid, eid, session["as_of"]) or not isinstance(snapshot.get("bars"), list):
            self.log_action("FETCH", "MISMATCH_DISCARDED", sid, eid, {"snapshot_event": snapshot.get("event_id")})
            return None
        bars = snapshot["bars"]
        reference = self.archive(session, snapshot)
        self.log_action("FETCH", "OK", sid, eid, {"rows": len(bars), "snapshot": reference,
                                                  "data_sha256": canonical_sha256(bars)})
        valid, problems = validate_bars(bars)
        self.metrics.data_quality_ok.set(0 if problems else 1)
        self.metrics.invalid_rows.set(len(problems))
        if problems:
            self.metrics.validation_failures.inc()
        self.log_action("VALIDATE", "FAILED" if problems else "PASSED", sid, eid,
                        {"invalid_rows": len(problems), "examples": problems[:5]})
        history = self.merge_history(valid, bars, session["as_of"])
        bundle = self.model()
        clean_latest = len(history) and history["date"].iloc[-1] == session["as_of"] and \
            not any(p["date"] >= session["as_of"] for p in problems)
        if bundle and clean_latest:
            self.check_drift(history, bundle, sid, eid)
        else:
            self.log_action("DRIFT_CHECK", "SKIPPED", sid, eid,
                            {"reason": "invalid latest data or no model", "statistic": None, "threshold": 1.0})
        payload = self.decide(session, bars, history, problems, bundle)
        baseline = 0.5
        if len(history) > 1:
            ups = (history["close"].diff().dropna() > 0).tail(60)
            baseline = float(np.clip(ups.mean(), *PROB_BOUNDS))
        record = {"state": "PENDING", "payload": payload, "baseline": baseline, "attempts": 0,
                  "receipt": None, "snapshot": reference}
        write_json(path, record)  # persisted before the first send
        self.remember(latest_prediction=payload, last_event_id=eid)
        self.log_action("PREDICT" if payload["status"] == "PREDICTED" else "ABSTAIN",
                        payload["reason_code"], sid, eid,
                        {"probability_up": payload["probability_up"], "direction": payload["direction"]})
        self.submit(path, record, session.get("deadline_utc"))
        self.metrics.latency.observe(time.monotonic() - started)
        self.maybe_retrain(history)  # after submission so training never delays the deadline
        self.remember(state="IDLE")
        return read_json(path)

    def submit(self, path, record, deadline_utc, max_attempts=60):
        payload = record["payload"]
        sid, eid = payload["session_id"], payload["event_id"]
        deadline = None
        if deadline_utc:
            deadline = dt.datetime.fromisoformat(deadline_utc.replace("Z", "+00:00")).timestamp()
        delay = 1.0
        for _ in range(max_attempts):
            record["attempts"] += 1
            write_json(path, record)
            status, receipt, error, retry = self.client.post("/v1/predictions", payload)
            append_jsonl(Path(self.cfg.evidence_path) / "predictions.jsonl",
                         {"timestamp_utc": now_utc(), "roll_no": self.cfg.roll_no, "session_id": sid,
                          "event_id": eid, "attempt_no": record["attempts"], "payload": payload,
                          "http_status": status, "receipt": receipt, "error": error})
            if status in (200, 201) and (receipt or {}).get("receipt_id"):
                record.update(state="ACCEPTED", receipt=receipt)
                write_json(path, record)
                self.metrics.predictions.labels(payload["status"]).inc()
                self.remember(last_receipt_id=receipt["receipt_id"])
                self.log_action("SUBMIT", "ACCEPTED", sid, eid, {"receipt_id": receipt["receipt_id"]})
                return True
            self.metrics.submission_failures.inc()
            if status is not None and status != 429 and status < 500 and status not in (200, 201):
                record["state"] = "FAILED"
                write_json(path, record)
                self.log_action("ERROR", f"SUBMIT_HTTP_{status}", sid, eid, {"error": error})
                return False
            wait = retry if retry is not None else delay
            delay = min(delay * 2, 8.0)
            if deadline and time.time() + wait >= deadline:
                break
            self.sleep(wait)
        self.log_action("ERROR", "SUBMIT_NOT_CONFIRMED", sid, eid, {"attempts": record["attempts"]})
        return False

    # ---------- listener ----------
    def tick(self) -> float:
        """One poll. Returns the number of seconds to wait."""
        session = self.client.session()
        self.metrics.last_poll.set(time.time())
        wait = float(session.get("poll_seconds") or self.cfg.poll_seconds)
        if session.get("session_id") != self.cfg.session_id or session.get("symbol") != "NVDA":
            self.log_action("ERROR", "SESSION_MISMATCH", details={"received": session.get("session_id")})
            return max(wait, 10)
        phase, sid = session.get("phase"), session["session_id"]
        if phase == "OPEN":
            if self.process_event(session) is None:
                return 0.5
            if self.memory["pending_retrain"]:
                self.maybe_retrain(self.history())
        elif phase == "WAITING":
            if self.memory["state"] != "WAITING":
                snapshot = self.client.bars(self.cfg.bars_limit)
                valid, problems = validate_bars(snapshot.get("bars") or [])
                self.merge_history(valid, snapshot.get("bars") or [], session.get("as_of"))
                self.log_action("FETCH", "WARMUP", sid, None, {"rows": len(valid), "invalid": len(problems)})
                self.remember(state="WAITING")
        elif phase == "CLOSED":
            eid = session.get("event_id")
            if eid:
                path = self.decision_path(sid, eid)
                record = read_json(path)
                if record and record["state"] == "PENDING":
                    self.submit(path, record, None, max_attempts=1)
            self.remember(state="CLOSED")
        elif phase == "FINISHED":
            if self.memory["finished"] != sid:
                snapshot = self.client.bars(self.cfg.bars_limit)
                valid, problems = validate_bars(snapshot.get("bars") or [])
                history = self.merge_history(valid, snapshot.get("bars") or [], session.get("as_of"))
                outcomes = self.matured_outcomes(history)
                self.log_action("VALIDATE", "FINAL_SETTLEMENT", sid, None,
                                {"matured_outcomes": len(outcomes), "invalid_rows": len(problems)})
                self.remember(finished=sid, state="FINISHED")
            self.maybe_retrain(self.history())
            return max(wait, 15)
        return wait

    def send_evidence(self):
        while not self.stop.is_set():
            try:
                wait = self.evidence.flush(self.client)
            except Exception:  # noqa: BLE001
                log.exception("evidence delivery failed")
                wait = 5
            self.metrics.pending_evidence.set(len(self.evidence.pending()))
            self.stop.wait(wait)

    def run(self):
        while not self.stop.is_set():
            try:
                if not self.model():
                    self.bootstrap()
                break
            except Exception:  # noqa: BLE001
                log.exception("bootstrap failed")
                self.stop.wait(5)
        if self.cfg.data_mode == "offline":
            self.offline_check()
            return
        threading.Thread(target=self.send_evidence, daemon=True).start()
        while not self.stop.is_set():
            try:
                wait = self.tick()
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                self.log_action("ERROR", f"HTTP_{code}", self.cfg.session_id, None,
                                {"hint": "check token/session" if code in (401, 403) else "will retry"})
                retry = exc.response.headers.get("Retry-After", "")
                wait = float(retry) if retry.isdigit() else (30 if code in (401, 403) else self.cfg.poll_seconds)
            except Exception as exc:  # noqa: BLE001 - the listener must keep running
                log.warning("poll failed: %s", type(exc).__name__)
                wait = self.cfg.poll_seconds
            self.stop.wait(wait)

    def offline_check(self):
        """Offline mode: validate the CSV and run one drift check. Never contacts any API."""
        history = load_dataset(self.cfg.dataset_path, self.state_dir)
        bundle = self.model()
        self.log_action("VALIDATE", "PASSED", details={"rows": len(history)})
        if bundle:
            self.check_drift(history, bundle, None, None)
            self.maybe_retrain(history)
        self.remember(state="OFFLINE_IDLE")
