import datetime as dt

import numpy as np
import polars as pl
import pytest

from csr.costs import bounce_half_spread, roll_half_spread


def _trades(prices, sides, gaps_ms):
    t0 = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)
    ts = [t0 + dt.timedelta(milliseconds=int(g)) for g in np.cumsum([0, *gaps_ms])]
    return pl.DataFrame({"agg_trade_id": list(range(len(prices))), "ts": ts, "price": prices,
                         "side": sides}).with_columns(pl.col("ts").cast(pl.Datetime("ns", "UTC")))


def test_bounce_recovers_constant_spread():
    # bid 99.99, ask 100.01: buys at the ask, sells at the bid; half spread = 0.01 / 100
    sides = [1, -1, 1, 1, -1, 1, -1]
    prices = [100.01 if s > 0 else 99.99 for s in sides]
    out = bounce_half_spread(_trades(prices, sides, [10] * 6))
    assert out["half_spread"] == pytest.approx(0.0001, rel=1e-9)
    assert out["n_pairs"] == 5  # one same-side pair excluded


def test_bounce_ignores_pairs_far_apart():
    out = bounce_half_spread(_trades([100.01, 99.99], [1, -1], [5000]))
    assert out["n_pairs"] == 0 and np.isnan(out["half_spread"])


def test_roll_on_pure_bounce():
    # Roll: price alternates between bid and ask at random -> s = 2 * sqrt(-cov) = full spread
    rng = np.random.default_rng(0)
    side = rng.choice([-1, 1], 200_000)
    p = 100 + 0.01 * side   # spread 0.02, half spread 0.01
    assert roll_half_spread(p) == pytest.approx(0.01 / 100, rel=0.02)
