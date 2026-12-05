"""Environment configuration. Quality and drift thresholds are deliberately NOT here (frozen in code)."""
import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_url: str
    token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    state_path: Path
    mlflow_path: Path


def _namespace(get) -> str:
    """Keep model, history and decisions per session so mock bars never reach another session."""
    if get("DATA_MODE", "offline").lower() == "offline":
        return "offline"
    return "session-" + re.sub(r"[^A-Za-z0-9_.-]", "_", get("SESSION_ID"))


def load_config(env=None) -> Config:
    env = os.environ if env is None else env
    get = lambda k, d="": (env.get(k) or d).strip()
    cfg = Config(
        roll_no=get("ROLL_NO"),
        data_mode=get("DATA_MODE", "offline").lower(),
        dataset_path=Path(get("DATASET_PATH", "/data/nvda.csv")),
        market_url=get("MARKET_API_URL").rstrip("/"),
        token=get("MARKET_API_TOKEN"),
        session_id=get("SESSION_ID"),
        poll_seconds=float(get("POLL_SECONDS", "5")),
        bars_limit=int(get("BARS_LIMIT", "750")),
        evidence_path=Path(get("EVIDENCE_PATH", "/evidence")),
        state_path=Path(get("STATE_PATH", "/state")) / _namespace(get),
        mlflow_path=Path(get("STATE_PATH", "/state")),
    )
    if not cfg.roll_no:
        raise ValueError("ROLL_NO is required")
    if cfg.data_mode not in ("offline", "replay"):
        raise ValueError("DATA_MODE must be 'offline' or 'replay'")
    if not 1 <= cfg.bars_limit <= 1500:
        raise ValueError("BARS_LIMIT must be between 1 and 1500")
    if cfg.poll_seconds <= 0:
        raise ValueError("POLL_SECONDS must be positive")
    if cfg.data_mode == "replay":
        missing = [k for k, v in (("MARKET_API_URL", cfg.market_url), ("MARKET_API_TOKEN", cfg.token),
                                  ("SESSION_ID", cfg.session_id)) if not v]
        if missing:
            raise ValueError("replay mode requires: " + ", ".join(missing))
    return cfg
