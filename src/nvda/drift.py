"""Data drift (distributions) and bias (error on matured outcomes). Thresholds are frozen here."""
import math

import numpy as np

WINDOW = 20            # recent sessions compared with the model's reference period
REFERENCE_ROWS = 250   # last year of the model's training data
VOL_RATIO_LIMIT = 2.0  # recent/reference return std (or its inverse)
MEAN_Z_LIMIT = 3.0     # standard errors of the 20-session mean return
VOLUME_FACTOR = 2.0    # median volume ratio (or its inverse)
PERF_WINDOW, PERF_MIN = 30, 20
PERF_BRIER_MARGIN = 0.03
BIAS_LIMIT = 0.25      # |mean probability - observed UP share|


def reference_stats(df) -> dict:
    tail = df.tail(REFERENCE_ROWS + 1)
    ret = tail["close"].pct_change().dropna()
    return {"ret_mean": float(ret.mean()), "ret_std": float(ret.std()),
            "volume_median": float(tail["volume"].median()), "rows": int(len(ret))}


def data_drift(df, reference) -> dict:
    """Each signal is scaled so that a score above 1.0 means its threshold is exceeded."""
    if len(df) < WINDOW + 1 or reference["ret_std"] <= 0:
        return {}
    ret = df["close"].pct_change().iloc[-WINDOW:]
    ratio = max(float(ret.std()) / reference["ret_std"], 1e-9)
    z = (float(ret.mean()) - reference["ret_mean"]) / (reference["ret_std"] / math.sqrt(WINDOW))
    vol = max(float(df["volume"].iloc[-WINDOW:].median()), 1.0)
    vratio = vol / max(reference["volume_median"], 1.0)
    return {
        "volatility": {"value": ratio, "threshold": VOL_RATIO_LIMIT,
                       "score": abs(math.log(ratio)) / math.log(VOL_RATIO_LIMIT)},
        "return_mean": {"value": z, "threshold": MEAN_Z_LIMIT, "score": abs(z) / MEAN_Z_LIMIT},
        "volume": {"value": vratio, "threshold": VOLUME_FACTOR,
                   "score": abs(math.log(vratio)) / math.log(VOLUME_FACTOR)},
    }


def performance_drift(outcomes) -> dict:
    """outcomes: list of {probability_up, label, baseline}, oldest first, matured only."""
    recent = outcomes[-PERF_WINDOW:]
    if len(recent) < PERF_MIN:
        return {}
    p = np.array([o["probability_up"] for o in recent])
    y = np.array([o["label"] for o in recent])
    b = np.array([o["baseline"] for o in recent])
    excess = float(np.mean((p - y) ** 2) - np.mean((b - y) ** 2))
    bias = float(p.mean() - y.mean())
    return {
        "performance_brier": {"value": excess, "threshold": PERF_BRIER_MARGIN,
                              "score": max(excess, 0) / PERF_BRIER_MARGIN},
        "prediction_bias": {"value": bias, "threshold": BIAS_LIMIT, "score": abs(bias) / BIAS_LIMIT},
    }


def evaluate(df, reference, outcomes) -> dict:
    signals = {**data_drift(df, reference), **performance_drift(outcomes)}
    alerts = sorted(k for k, v in signals.items() if v["score"] > 1.0)
    return {"signals": signals, "alerts": alerts, "detected": bool(alerts),
            "statistic": max((v["score"] for v in signals.values()), default=0.0),
            "threshold": 1.0, "window": WINDOW, "matured_outcomes": len(outcomes)}
