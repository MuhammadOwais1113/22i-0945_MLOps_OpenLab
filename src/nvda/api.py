import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .client import MarketClient
from .config import load_config
from .metrics import Metrics


def create_app(cfg=None, agent=None, start=True):
    cfg = cfg or load_config()
    metrics = agent.metrics if agent else Metrics()
    if agent is None:
        client = MarketClient(cfg.market_url, cfg.token) if cfg.data_mode == "replay" else None
        agent = Agent(cfg, metrics, client)

    @asynccontextmanager
    async def lifespan(_app):
        if start:
            threading.Thread(target=agent.run, daemon=True, name="agent").start()
        yield
        agent.stop.set()

    app = FastAPI(title="NVDA Market Intelligence", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": cfg.roll_no}

    @app.get("/ready")
    def ready():
        bundle = agent.model()
        return JSONResponse({"ready": bool(bundle), "model_version": bundle["version"] if bundle else None},
                            status_code=200 if bundle else 503)

    @app.get("/prediction/latest")
    def latest():
        payload = agent.memory["latest_prediction"]
        if not payload:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted"}, 404)
        return payload

    @app.get("/metrics")
    def prometheus():
        agent.model()
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def status():
        keys = ("last_event_id", "state", "last_action", "drift_detected", "last_receipt_id")
        seen = agent.memory["last_action"] is not None
        return {"roll_no": cfg.roll_no, "model_version": agent.registry.read()["active"],
                **{k: agent.memory[k] if seen else None for k in keys}}

    return app


def main():
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        cfg = load_config()
    except ValueError as exc:
        raise SystemExit(f"configuration error: {exc}")
    uvicorn.run(create_app(cfg), host="0.0.0.0", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
