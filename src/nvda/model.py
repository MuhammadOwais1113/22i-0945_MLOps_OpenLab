"""Training, quality gate, MLflow lineage and the versioned file registry."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import file_sha256, frame_sha256
from .drift import reference_stats
from .features import FEATURES, build_features, training_frame
from .storage import file_lock, now_utc, read_json, write_json

# Frozen training and quality policy (see DECISIONS.md).
C_REGULARISATION = 0.003
TRAIN_WINDOW = 750        # most recent labelled rows
HOLDOUT = 60              # most recent labelled rows, unseen by the gate candidate
MIN_FIT_ROWS = 250
MIN_INCUMBENT_ROWS = 20   # holdout rows the incumbent never saw, needed for a fair comparison
MAX_WORSE_THAN_BASE = 0.003       # Brier
MAX_WORSE_THAN_INCUMBENT = 0.001  # Brier
PROB_BOUNDS = (0.05, 0.95)
BASE_WINDOW = 60


class InsufficientData(Exception):
    pass


def fit_pipeline(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C_REGULARISATION, max_iter=2000))
    return model.fit(x.values, y.values)


def predict_up(model, x) -> np.ndarray:
    return model.predict_proba(np.asarray(x, dtype=float))[:, 1]


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def base_rate_probs(y, start) -> np.ndarray:
    """Causal baseline: UP share of up to 60 labels known before each row."""
    y = np.asarray(y)
    return np.array([np.clip(y[max(0, i - BASE_WINDOW):i].mean(), *PROB_BOUNDS)
                     for i in range(start, len(y))])


def scores(p, y) -> dict:
    p, y = np.asarray(p), np.asarray(y)
    pred = p > 0.5
    recalls = [float((pred[y == k] == k).mean()) for k in (0, 1) if (y == k).any()]
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return {"brier": brier(p, y), "accuracy": float((pred == y).mean()),
            "balanced_accuracy": float(np.mean(recalls)),
            "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
            "n": int(len(y))}


def walk_forward(df, folds=12, step=50) -> dict:
    """Past-only evaluation: each block is predicted by a model fitted strictly before it."""
    x, y, _, _ = training_frame(df)
    start = len(y) - folds * step
    if start < MIN_FIT_ROWS:
        return {}
    probs = []
    for s in range(start, len(y), step):
        lo = max(0, s - TRAIN_WINDOW)
        model = fit_pipeline(x.iloc[lo:s], y.iloc[lo:s])
        probs += list(predict_up(model, x.iloc[s:s + step]))
    truth = y.iloc[start:].values
    model_s, base_s = scores(probs, truth), scores(base_rate_probs(y.values, start), truth)
    return {"model": model_s, "baseline": base_s,
            "brier_skill": 1 - model_s["brier"] / base_s["brier"]}


def quality_gate(candidate: dict, incumbent, baseline: dict, n_fit: int, probs,
                 candidate_vs_incumbent=None) -> dict:
    same_rows = candidate_vs_incumbent or candidate
    checks = {
        "enough_fit_rows": n_fit >= MIN_FIT_ROWS,
        "not_worse_than_baseline": candidate["brier"] <= baseline["brier"] + MAX_WORSE_THAN_BASE,
        "not_worse_than_incumbent": incumbent is None
        or same_rows["brier"] <= incumbent["brier"] + MAX_WORSE_THAN_INCUMBENT,
        "probabilities_sane": bool(np.isfinite(probs).all() and np.min(probs) >= PROB_BOUNDS[0]
                                   and np.max(probs) <= PROB_BOUNDS[1]),
    }
    return {"passed": all(checks.values()), "checks": checks,
            "criteria": {"min_fit_rows": MIN_FIT_ROWS, "holdout_rows": HOLDOUT,
                         "max_brier_above_baseline": MAX_WORSE_THAN_BASE,
                         "max_brier_above_incumbent": MAX_WORSE_THAN_INCUMBENT,
                         "probability_bounds": PROB_BOUNDS},
            "candidate": candidate, "incumbent": incumbent, "baseline": baseline,
            "candidate_on_incumbent_rows": candidate_vs_incumbent,
            "incumbent_comparison": "compared" if incumbent else "not_comparable_or_none"}


class Registry:
    def __init__(self, state_path):
        self.root = Path(state_path) / "models"
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "registry.json"
        self.state_path = Path(state_path)
        self._cache = {}

    def read(self) -> dict:
        return read_json(self.index, {"active": None, "previous": [], "versions": {}})

    def _load(self, version, entry):
        path = self.root / entry["file"]
        digest = file_sha256(path)
        if digest != entry["sha256"]:
            raise ValueError(f"hash mismatch for {version}")
        if digest not in self._cache:
            self._cache[digest] = joblib.load(path)
        return {**self._cache[digest], **entry, "version": version}

    def load_active(self):
        """Active model, falling back to earlier promoted versions if the artifact is damaged."""
        reg = self.read()
        for version in [reg["active"], *reversed(reg["previous"])]:
            if version:
                try:
                    return self._load(version, reg["versions"][version])
                except Exception:  # noqa: BLE001 - try the previous good model
                    continue
        return None

    def train(self, df, trigger: str, trainer=fit_pipeline, tracker=None) -> dict:
        """Train a candidate, apply the gate and promote only if it passes."""
        with file_lock(self.state_path / "train.lock"):
            return self._train(df, trigger, trainer, tracker)

    def _train(self, df, trigger, trainer, tracker):
        df = df.reset_index(drop=True)
        x, y, dates, label_dates = training_frame(df)
        split = len(y) - HOLDOUT
        if split < MIN_FIT_ROWS:
            raise InsufficientData(f"{len(y)} labelled rows; need {MIN_FIT_ROWS + HOLDOUT}")
        lo = max(0, split - TRAIN_WINDOW)
        gate_model = trainer(x.iloc[lo:split], y.iloc[lo:split])
        truth = y.iloc[split:].values
        cand_p = predict_up(gate_model, x.iloc[split:])
        incumbent = self.load_active()
        # Compare only on rows whose labels the incumbent never saw; otherwise it is scored in-sample.
        inc_scores, cand_same_rows = None, None
        if incumbent:
            unseen = (label_dates.iloc[split:] > incumbent["trained_through"]).values
            if unseen.sum() >= MIN_INCUMBENT_ROWS:
                inc_p = predict_up(incumbent["model"], x.iloc[split:])
                inc_scores = scores(inc_p[unseen], truth[unseen])
                cand_same_rows = scores(cand_p[unseen], truth[unseen])
        gate = quality_gate(scores(cand_p, truth), inc_scores,
                            scores(base_rate_probs(y.values, split), truth), split - lo, cand_p,
                            cand_same_rows)

        # Serving artifact: same frozen recipe refitted on all matured labels.
        full_lo = max(0, len(y) - TRAIN_WINDOW)
        model = trainer(x.iloc[full_lo:], y.iloc[full_lo:])
        reg = self.read()
        version = f"nvda-v{len(reg['versions']) + 1}"
        trained_through = str(label_dates.iloc[-1])
        used = df[df["date"] <= trained_through]
        path = self.root / f"{version}.joblib"
        reference = reference_stats(used)
        joblib.dump({"model": model, "features": FEATURES, "reference": reference}, path)
        entry = {"file": path.name, "sha256": file_sha256(path), "created_utc": now_utc(),
                 "trained_through": trained_through, "data_sha256": frame_sha256(used),
                 "trigger": trigger, "status": "promoted" if gate["passed"] else "rejected",
                 "replaces": reg["active"], "gate": gate,
                 "walk_forward": walk_forward(used), "mlflow_run_id": None}
        if tracker:
            entry["mlflow_run_id"] = tracker(version, entry, path)
        reg["versions"][version] = entry
        if gate["passed"]:
            if reg["active"]:
                reg["previous"].append(reg["active"])
            reg["active"] = version
        write_json(self.index, reg)
        write_json(self.root / f"{version}.json", entry)
        return {"version": version, **entry}


def predict_latest(bundle, df) -> float:
    row = build_features(df.reset_index(drop=True)).iloc[[-1]]
    if row.isna().any(axis=None):
        raise InsufficientData("incomplete feature window")
    p = float(predict_up(bundle["model"], row)[0])
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("model produced an invalid probability")
    return p


def mlflow_tracker(state_path):
    def track(version, entry, artifact):
        import mlflow

        root = Path(state_path).resolve()
        mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
        if mlflow.get_experiment_by_name("nvda-direction") is None:
            mlflow.create_experiment("nvda-direction", artifact_location=(root / "mlartifacts").as_uri())
        mlflow.set_experiment("nvda-direction")
        with mlflow.start_run(run_name=version) as run:
            mlflow.log_params({"model_family": "logistic_regression", "C": C_REGULARISATION,
                               "train_window": TRAIN_WINDOW, "holdout": HOLDOUT,
                               "features": ",".join(FEATURES), "trigger": entry["trigger"],
                               "data_sha256": entry["data_sha256"],
                               "trained_through": entry["trained_through"]})
            for prefix, block in (("holdout_candidate", entry["gate"]["candidate"]),
                                  ("holdout_baseline", entry["gate"]["baseline"]),
                                  ("holdout_incumbent", entry["gate"]["incumbent"]),
                                  ("walk_forward", entry["walk_forward"].get("model"))):
                if block:
                    mlflow.log_metrics({f"{prefix}_{k}": v for k, v in block.items()})
            mlflow.set_tags({"model_version": version, "decision": entry["status"],
                             "model_sha256": entry["sha256"]})
            mlflow.log_artifact(str(artifact), "model")
            mlflow.log_dict(entry["gate"], "quality_gate.json")
            return run.info.run_id

    return track
