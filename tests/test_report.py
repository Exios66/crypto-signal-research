"""The pre-registered success rule, end to end from a feature to a verdict.

A ``sign:`` model already predicts registered sign x feature, so the rule must not apply
the sign a second time: a feature that moves returns in the registered direction gives a
positive IC whatever the registered sign is.
"""

import datetime as dt

import numpy as np
import polars as pl

from csr.metrics import summarize_ic
from csr.models import SignModel
from csr.report import hypothesis_rows, verdict


def _ic_row(feature_effect: float, registered_sign: float, seed: int = 0) -> dict:
    """IC summary of a sign model on synthetic days where returns = effect x feature + noise."""
    rng = np.random.default_rng(seed)
    n_days, per_day = 20, 500
    x = rng.standard_normal(n_days * per_day)
    y = feature_effect * x + rng.standard_normal(x.size)
    day = np.repeat(np.arange(n_days), per_day)
    pred = SignModel(registered_sign).predict(x[:, None])
    return summarize_ic(pred, y, day, reps=500, block=1, nw_lags=5, seed=1)


def test_negative_registered_sign_confirmed_by_negative_effect():
    row = _ic_row(feature_effect=-0.3, registered_sign=-1.0)  # reversal, as registered
    assert row["mean_ic"] > 0 and verdict(row) == "yes"


def test_negative_registered_sign_rejected_by_positive_effect():
    row = _ic_row(feature_effect=+0.3, registered_sign=-1.0)  # continuation: wrong sign
    assert row["mean_ic"] < 0 and verdict(row) == "wrong sign"


def test_positive_registered_sign_and_no_effect():
    assert verdict(_ic_row(+0.3, +1.0)) == "yes"
    assert verdict(_ic_row(0.0, +1.0)) == "no"


def test_hypothesis_needs_two_horizons_in_three_of_four_cells():
    rows = []
    for sym in ("BTCUSDT", "ETHUSDT"):
        for mkt in ("spot", "futures"):
            ok = not (sym == "BTCUSDT" and mkt == "futures")  # three of four cells pass
            for h in (1, 5, 30):
                lo = 0.01 if ok and h < 30 else -0.01
                rows.append({"symbol": sym, "market": mkt, "model": "sign:large_rev",
                             "horizon_s": h, "label": "ret", "mean_ic": lo + 0.01,
                             "ic_lo": lo, "ic_hi": lo + 0.02, "date": dt.date(2026, 1, 1)})
    out = hypothesis_rows(pl.DataFrame(rows))
    h3 = [r for r in out if r[0] == "H3"][0]
    assert h3[3] == "**supported**"
    # remove one more passing cell: two of four is not enough
    rows = [r | ({"ic_lo": -0.01, "ic_hi": 0.01} if r["symbol"] == "ETHUSDT" and
                 r["market"] == "futures" else {}) for r in rows]
    h3 = [r for r in hypothesis_rows(pl.DataFrame(rows)) if r[0] == "H3"][0]
    assert h3[3] == "**not supported**"
