"""python -m nvda.cli train | export-evidence"""
import json
import logging
import shutil
import sys
from pathlib import Path

from .agent import Agent
from .config import load_config
from .metrics import Metrics
from .storage import read_json, write_json


def train(cfg):
    agent = Agent(cfg, Metrics(), background=False)
    # offline: development CSV; replay: currently visible data
    df = agent.history()
    result = agent.run_training("manual", df, None, None)
    if not result:
        raise SystemExit("training failed or blocked; see agent_events.jsonl")
    print(json.dumps({k: result[k] for k in ("version", "status", "sha256", "trained_through",
                                             "mlflow_run_id", "walk_forward")}, indent=2))


def export_evidence(cfg, out):
    out = Path(out)
    reg = read_json(Path(cfg.state_path) / "models" / "registry.json")
    if not reg:
        raise SystemExit("no models yet")
    active = reg["versions"][reg["active"]]
    write_json(out / "registry.json", reg)
    write_json(out / "model_manifest.json", {
        "model_path": f"models/{active['file']}", "model_version": reg["active"],
        "model_sha256": active["sha256"], "trained_through": active["trained_through"],
        "data_sha256": active["data_sha256"], "dvc_revision": "data-v2",
        "mlflow_run_id": active["mlflow_run_id"],
        "validation_metrics": {"holdout": active["gate"]["candidate"],
                               "walk_forward": active["walk_forward"]}})
    for name in ("agent_events.jsonl", "predictions.jsonl", "agent_receipts.jsonl"):
        source = Path(cfg.evidence_path) / name
        if source.is_file() and source.resolve() != (out / name).resolve():
            shutil.copy(source, out / name)
    print(f"exported to {out}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    cfg = load_config()
    if argv[:1] == ["train"]:
        train(cfg)
    elif argv[:1] == ["export-evidence"]:
        export_evidence(cfg, argv[1] if len(argv) > 1 else cfg.evidence_path)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
