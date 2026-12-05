import copy

import numpy as np
import pytest

from nvda.config import load_config
from nvda.data import canonical_sha256, validate_bars
from nvda.features import build_features, make_labels, training_frame

BAR = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 10}


@pytest.mark.parametrize("change", [{"close": None}, {"volume": -1}, {"volume": 1.5}, {"high": 100.0},
                                    {"low": -1.0}, {"date": "2025-13-01"}, {"open": float("nan")}])
def test_bad_rows_are_rejected(change):
    valid, problems = validate_bars([{**BAR, **change}])
    assert len(valid) == 0 and problems


def test_duplicate_dates_are_not_trusted_and_zero_volume_is_allowed():
    valid, problems = validate_bars([BAR, copy.copy(BAR)])
    assert len(valid) == 0 and problems
    assert not validate_bars([{**BAR, "volume": 0}])[1]


def test_canonical_hash_is_order_independent_and_none_for_nan():
    other = {**BAR, "date": "2025-03-07"}
    assert canonical_sha256([BAR, other]) == canonical_sha256([other, BAR])
    assert canonical_sha256([{**BAR, "close": float("nan")}]) is None


def test_features_do_not_see_the_future(dataset):
    cut = 300
    changed = dataset.copy()
    changed.loc[cut:, ["open", "high", "low", "close", "volume"]] *= 3
    np.testing.assert_allclose(build_features(dataset).iloc[:cut], build_features(changed).iloc[:cut])


def test_labels_next_session_ties_down_last_unknown(dataset):
    df = dataset.head(4).copy()
    df["close"] = [10.0, 11.0, 11.0, 12.0]
    labels = make_labels(df)
    assert list(labels.iloc[:3]) == [1, 0, 1] and np.isnan(labels.iloc[3])
    x, y, dates, label_dates = training_frame(dataset)
    assert (label_dates.values > dates.values).all()
    assert dates.iloc[-1] == dataset["date"].iloc[-2]


def test_replay_requires_credentials():
    with pytest.raises(ValueError, match="MARKET_API_TOKEN"):
        load_config({"ROLL_NO": "1", "DATA_MODE": "replay"})
    assert load_config({"ROLL_NO": "0012"}).roll_no == "0012"
