import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

from mock_server import SESSION, TOKEN, Market, create_mock  # noqa: E402
from nvda.agent import Agent  # noqa: E402
from nvda.config import load_config  # noqa: E402
from nvda.data import load_dataset, restore_from_dvc_cache  # noqa: E402
from nvda.metrics import Metrics  # noqa: E402


@pytest.fixture(scope="session")
def csv_path(tmp_path_factory):
    return restore_from_dvc_cache(tmp_path_factory.mktemp("data") / "nvda.csv")


@pytest.fixture(scope="session")
def dataset(csv_path):
    return load_dataset(csv_path)


class Client:
    """Adapter giving the Agent the MarketClient interface on top of the in-process mock."""

    def __init__(self, app):
        from nvda.client import MarketClient

        self.inner = MarketClient("http://testserver", TOKEN)
        self.inner.http = TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})

    def __getattr__(self, name):
        return getattr(self.inner, name)


@pytest.fixture
def make_env(tmp_path, csv_path):
    def build(**market_args):
        market = Market(csv_path, **market_args)
        app = create_mock(market)
        cfg = load_config({"ROLL_NO": "00X-0001", "DATA_MODE": "replay", "DATASET_PATH": str(csv_path),
                           "MARKET_API_URL": "http://testserver", "MARKET_API_TOKEN": TOKEN,
                           "SESSION_ID": SESSION, "STATE_PATH": str(tmp_path / "state"),
                           "EVIDENCE_PATH": str(tmp_path / "evidence")})
        client = Client(app)

        def new_agent(**kw):
            return Agent(cfg, Metrics(), kw.pop("client", client), tracker=lambda *a: None,
                         sleep=lambda s: None, background=False)

        return market, app, cfg, new_agent

    return build
