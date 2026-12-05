"""Scale-free features. Row t uses information available at the close of session t only."""
import numpy as np
import pandas as pd

FEATURES = ["ret_1", "ret_5", "ret_20", "vol_10", "vol_20", "range", "close_pos",
            "volume_ratio", "sma_gap"]
MIN_ROWS = 21  # rows needed to compute one complete feature vector


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    close, volume = df["close"].astype(float), df["volume"].astype(float)
    ret = close.pct_change()
    span = (df["high"] - df["low"]).astype(float)
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret
    out["ret_5"] = close.pct_change(5)
    out["ret_20"] = close.pct_change(20)
    out["vol_10"] = ret.rolling(10).std()
    out["vol_20"] = ret.rolling(20).std()
    out["range"] = span / close
    out["close_pos"] = ((close - df["low"]) / span.replace(0, np.nan)).where(span > 0, 0.5)
    out["volume_ratio"] = np.log1p(volume) - np.log1p(volume.rolling(20).mean())
    out["sma_gap"] = close / close.rolling(20).mean() - 1
    return out[FEATURES]


def make_labels(df: pd.DataFrame) -> pd.Series:
    """1 if the next close is strictly higher (ties are DOWN); NaN for the last row."""
    nxt = df["close"].shift(-1)
    return (nxt > df["close"]).astype(float).where(nxt.notna())


def training_frame(df: pd.DataFrame):
    """Return (X, y, dates, label_dates) for rows with complete features and a known label."""
    df = df.reset_index(drop=True)
    x, y = build_features(df), make_labels(df)
    mask = x.notna().all(axis=1) & y.notna()
    return x[mask], y[mask].astype(int), df["date"][mask], df["date"].shift(-1)[mask]
