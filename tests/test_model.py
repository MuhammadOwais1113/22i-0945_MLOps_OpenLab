import numpy as np

from nvda import model as m
from nvda.drift import data_drift, reference_stats


class Inverted:
    """A deliberately broken candidate: confident and wrong-headed."""

    def __init__(self, inner):
        self.inner = inner

    def predict_proba(self, x):
        return np.tile([0.01, 0.99], (len(x), 1))


def test_gate_promotes_then_rejects_and_keeps_incumbent(tmp_path, dataset):
    reg = m.Registry(tmp_path)
    first = reg.train(dataset, "bootstrap")
    assert first["status"] == "promoted" and first["trained_through"] <= dataset["date"].iloc[-1]
    bad = reg.train(dataset, "test", trainer=lambda x, y: Inverted(m.fit_pipeline(x, y)))
    assert bad["status"] == "rejected"
    assert reg.load_active()["version"] == first["version"]


def test_fallback_when_active_artifact_is_corrupt(tmp_path, dataset):
    reg = m.Registry(tmp_path)
    reg.train(dataset, "bootstrap")
    index = reg.read()
    second = reg.train(dataset, "again")
    assert second["status"] == "promoted", index
    (reg.root / second["file"]).write_bytes(b"broken")
    assert reg.load_active()["version"] == "nvda-v1"


def test_insufficient_data_blocks_training(tmp_path, dataset):
    try:
        m.Registry(tmp_path).train(dataset.head(100), "x")
    except m.InsufficientData:
        return
    raise AssertionError("expected InsufficientData")


def test_drift_detects_volatility_shift(dataset):
    reference = reference_stats(dataset)
    shocked = dataset.copy()
    factor = np.where(np.arange(20) % 2, 1.2, 0.8)
    shocked.loc[shocked.index[-20:], "close"] *= factor
    assert data_drift(shocked, reference)["volatility"]["score"] > 1


def test_gate_rejects_candidate_worse_than_incumbent():
    good, bad, base = {"brier": 0.240}, {"brier": 0.245}, {"brier": 0.250}
    gate = m.quality_gate(bad, good, base, 500, np.array([0.5]))
    assert not gate["passed"] and not gate["checks"]["not_worse_than_incumbent"]
    assert m.quality_gate(good, good, base, 500, np.array([0.5]))["passed"]
