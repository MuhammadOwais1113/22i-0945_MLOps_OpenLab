"""Ingestion, validation, canonical hashing and DVC-cache restore."""
import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path

import pandas as pd

COLUMNS = ["date", "open", "high", "low", "close", "volume"]
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ROOT = Path(__file__).resolve().parents[2]


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def row_errors(bar) -> list:
    if not isinstance(bar, dict) or any(c not in bar for c in COLUMNS):
        return ["missing_field"]
    errors = []
    date = bar["date"]
    try:
        if not (isinstance(date, str) and DATE_RE.match(date)):
            raise ValueError
        dt.date.fromisoformat(date)
    except ValueError:
        errors.append("bad_date")
    prices = [bar[c] for c in ("open", "high", "low", "close")]
    if not all(_is_number(p) and p > 0 for p in prices):
        errors.append("bad_price")
    else:
        o, h, l, c = prices
        if not (l <= o <= h and l <= c <= h):
            errors.append("ohlc_inconsistent")
    v = bar["volume"]
    if not (_is_number(v) and v >= 0 and float(v).is_integer()):
        errors.append("bad_volume")
    return errors


def validate_bars(bars):
    """Return (valid_df, problems). Bad rows are excluded, never repaired or filled."""
    problems, good, seen = [], [], {}
    previous = ""
    for i, bar in enumerate(bars):
        errors = row_errors(bar)
        date = str(bar.get("date")) if isinstance(bar, dict) else "None"
        if date in seen:
            errors.append("duplicate_date")
            good = [g for g in good if g["date"] != date]  # neither copy can be trusted
        elif date < previous:
            errors.append("out_of_order")
        seen[date] = i
        previous = max(previous, date)
        if errors:
            problems.append({"index": i, "date": date, "errors": errors})
        else:
            good.append({c: bar[c] for c in COLUMNS})
    df = pd.DataFrame(good, columns=COLUMNS).sort_values("date").reset_index(drop=True)
    return df.astype({c: float for c in COLUMNS[1:]}), problems


def canonical_sha256(bars):
    try:
        ordered = sorted(bars, key=lambda b: str(b.get("date")))
        text = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False)
    except (TypeError, ValueError, AttributeError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def frame_sha256(df: pd.DataFrame) -> str:
    records = df[COLUMNS].to_dict("records")
    for r in records:
        r["volume"] = int(r["volume"])
    return canonical_sha256(records)


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def restore_from_dvc_cache(target: Path, root: Path = ROOT) -> Path:
    """Rebuild data/nvda.csv from the packaged DVC remote, verifying the recorded md5."""
    pointer = (root / "data" / "nvda.csv.dvc").read_text()
    md5 = re.search(r"md5:\s*([0-9a-f]{32})", pointer).group(1)
    blob = (root / "dvc_storage" / "files" / "md5" / md5[:2] / md5[2:]).read_bytes()
    if hashlib.md5(blob).hexdigest() != md5:
        raise ValueError("DVC object hash mismatch")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(blob)
    return target


def load_dataset(path: Path, state_path: Path = None) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        path = restore_from_dvc_cache(Path(state_path or ROOT / "state") / "dataset" / "nvda.csv")
    raw = pd.read_csv(path)
    if list(raw.columns) != COLUMNS:
        raise ValueError(f"dataset columns must be {COLUMNS}, got {list(raw.columns)}")
    df, problems = validate_bars(raw.to_dict("records"))
    if problems:
        raise ValueError(f"development dataset has {len(problems)} invalid rows: {problems[:3]}")
    return df
