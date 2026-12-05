"""Local traces plus a durable outbox for the central /v1/agent-events endpoint."""
import time
import uuid
from pathlib import Path

from .storage import append_jsonl, now_utc, read_json, write_json


class Evidence:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dir = Path(cfg.evidence_path)
        self.outbox = Path(cfg.state_path) / "outbox"
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.dir.mkdir(parents=True, exist_ok=True)

    def record(self, action, outcome, *, session_id=None, event_id=None, model_version=None,
               details=None, central=True):
        row = {"timestamp_utc": now_utc(), "roll_no": self.cfg.roll_no, "session_id": session_id,
               "event_id": event_id, "action": action, "outcome": outcome,
               "model_version": model_version, "details": details or {}}
        append_jsonl(self.dir / "agent_events.jsonl", row)
        evidence_id = f"{(event_id or 'session')[:60]}-{action.lower()}-{uuid.uuid4().hex[:16]}"
        if central and self.cfg.data_mode == "replay" and session_id == self.cfg.session_id:
            payload = {"schema_version": "1.0", **row, "evidence_id": evidence_id}
            write_json(self.outbox / f"{time.time_ns()}-{uuid.uuid4().hex[:6]}.json", payload)
        return evidence_id

    def pending(self):
        return sorted(self.outbox.glob("*.json"))

    def flush(self, client, limit=50):
        """Deliver queued evidence. Returns seconds to wait before the next attempt."""
        for path in self.pending()[:limit]:
            payload = read_json(path)
            status, receipt, error, retry = client.post("/v1/agent-events", payload)
            append_jsonl(self.dir / "agent_receipts.jsonl",
                         {"payload": payload, "http_status": status, "receipt": receipt,
                          "timestamp_utc": now_utc(), "error": error})
            if status in (200, 201):
                path.unlink(missing_ok=True)
            elif status is None or status == 429 or status >= 500:
                return retry or 2.0
            else:  # permanent rejection: keep it for inspection, do not retry blindly
                dead = path.parent.parent / "outbox_rejected"
                dead.mkdir(exist_ok=True)
                path.replace(dead / path.name)
        return 0.5
