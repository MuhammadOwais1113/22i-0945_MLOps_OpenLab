"""Student-built mock of the instructor API. All replay bars are FABRICATED test fixtures.

Scenario by event number: normal, then a volatility/volume shift, one malformed bar (repaired
on the next release), then FINISHED.
"""
import csv
import datetime as dt
import os
import random
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

TOKEN = os.environ.get("MOCK_TOKEN", "mock-token")
SESSION = os.environ.get("MOCK_SESSION", "demo-01")


class Market:
    def __init__(self, dataset, events=30, shift_at=8, bad_at=20, event_seconds=10.0, seed=7):
        with open(dataset) as f:
            self.bars = [{"date": r["date"], **{k: float(r[k]) for k in ("open", "high", "low", "close")},
                          "volume": int(float(r["volume"]))} for r in csv.DictReader(f)]
        self.start_len, self.events, self.shift_at, self.bad_at = len(self.bars), events, shift_at, bad_at
        self.event_seconds, self.rng = event_seconds, random.Random(seed)
        day = dt.date.fromisoformat(self.bars[-1]["date"])
        self.dates = []
        while len(self.dates) < events + 2:
            day += dt.timedelta(days=1)
            if day.weekday() < 5:
                self.dates.append(day.isoformat())
        for i in range(events + 1):
            prev = self.bars[-1]["close"]
            shifted = i + 1 >= shift_at
            close = round(prev * (1 + self.rng.gauss(0.001, 0.09 if shifted else 0.02)), 2)
            self.bars.append({"date": self.dates[i], "open": round(prev, 2),
                              "high": round(max(prev, close) * 1.01, 2), "low": round(min(prev, close) * 0.99, 2),
                              "close": close, "volume": int(self.rng.uniform(1, 2) * (5e7 if shifted else 1.5e7))})
        self.receipts, self.evidence = {}, {}

    def snapshot(self, n, limit):
        """Bars visible at event n (0 = warm-up)."""
        visible = [dict(b) for b in self.bars[: self.start_len + n]][-limit:]
        if n == self.bad_at:
            visible[-1]["close"] = None
        return visible


def create_mock(market, clock=None):
    app = FastAPI()
    state = {"event": 0, "opened": None}
    app.state.market, app.state.control = market, state

    def advance():
        if clock is None:
            return
        now = clock()
        if state["opened"] is None:
            state["opened"] = now
        elif now - state["opened"] >= market.event_seconds and state["event"] <= market.events:
            state["event"] += 1
            state["opened"] = now

    def session():
        n = state["event"]
        phase = "WAITING" if n == 0 else "FINISHED" if n > market.events else "OPEN"
        is_open = phase == "OPEN"
        bars = market.snapshot(n, 1)
        deadline = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=market.event_seconds)
                    ).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {"session_id": SESSION, "symbol": "NVDA", "mode": "REPLAY", "phase": phase,
                "as_of": None if n == 0 else bars[-1]["date"],
                "next_session": market.dates[n] if is_open else None,
                "event_id": f"evt-{n:04d}" if is_open else None,
                "deadline_utc": deadline if is_open else None, "poll_seconds": 1}

    def error(status, code):
        return JSONResponse({"error_code": code, "message": code.lower()}, status)

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if request.url.path.startswith("/v1") and request.headers.get("authorization") != f"Bearer {TOKEN}":
            return error(401, "UNAUTHORIZED")
        return await call_next(request)

    @app.get("/v1/session")
    def get_session():
        advance()
        return session()

    @app.get("/v1/bars")
    def get_bars(limit: int = 750):
        s = session()
        return {"session_id": SESSION, "event_id": s["event_id"], "as_of": s["as_of"],
                "bars": market.snapshot(state["event"], limit)}

    def accept(store, key, payload):
        if key in store:
            if store[key][0] != payload:
                return error(409, "CONFLICT")
            return JSONResponse(store[key][1], 200)
        receipt = {"receipt_id": uuid.uuid4().hex, "status": "ACCEPTED",
                   "accepted_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        store[key] = (payload, receipt)
        return JSONResponse(receipt, 201)

    @app.post("/v1/predictions")
    async def predictions(request: Request):
        p = await request.json()
        key = (p.get("session_id"), p.get("event_id"))
        if key not in market.receipts and p.get("event_id") != session()["event_id"]:
            return error(409, "CLOSED")
        if p.get("status") == "PREDICTED" and not 0 <= p.get("probability_up", -1) <= 1:
            return error(422, "INVALID")
        return accept(market.receipts, key, p)

    @app.post("/v1/agent-events")
    async def agent_events(request: Request):
        p = await request.json()
        required = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id",
                    "timestamp_utc", "action", "outcome", "model_version", "details"}
        if set(p) != required:
            return error(422, "INVALID")
        return accept(market.evidence, p["evidence_id"], p)

    return app


if __name__ == "__main__":
    import sys
    import time

    import uvicorn

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from nvda.data import restore_from_dvc_cache

    path = restore_from_dvc_cache(__import__("pathlib").Path("/tmp/mock/nvda.csv"))
    market = Market(path, event_seconds=float(os.environ.get("MOCK_EVENT_SECONDS", "15")))
    uvicorn.run(create_mock(market, clock=time.monotonic), host="0.0.0.0", port=9000, log_level="warning")
