import datetime as dt
import math

import numpy as np
import polars as pl

from csr.bars import one_second_bars
from csr.features.basis import basis_features
from csr.features.flow import flow_imbalance, flow_imbalance_np
from csr.features.reversal import daily_thresholds, decay, large_trade_reversal


def test_flow_matches_hand_values():
    bars = pl.DataFrame({"ts": list(range(4)), "buy_vol": [1.0, 0.0, 3.0, 0.0],
                         "sell_vol": [1.0, 2.0, 0.0, 0.0]})
    f = flow_imbalance(bars, [1, 2])
    assert f["flow_1s"].to_list() == [0.0, -1.0, 1.0, 0.0]
    assert f["flow_2s"].to_list() == [0.0, (1 - 3) / 4, (3 - 2) / 5, 1.0]


def test_flow_numpy_reference_matches_polars(trades):
    bars = one_second_bars(trades)
    for w in (1, 5, 30, 60):
        a = flow_imbalance(bars, [w])[f"flow_{w}s"].to_numpy()
        b = flow_imbalance_np(bars["buy_vol"].to_numpy(), bars["sell_vol"].to_numpy(), w)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


def test_basis_z():
    ts = list(range(10))
    spot = pl.DataFrame({"ts": ts, "last": [100.0] * 10})
    fut = pl.DataFrame({"ts": ts, "last": [100.0 * math.exp(0.001 * i) for i in ts]})
    b = basis_features(spot, fut, window=4, min_periods=4)
    assert np.allclose(b["basis"].to_numpy(), 0.001 * np.arange(10))
    assert b["basis_z"][2] is None
    # basis rising linearly: z of the last of 4 equally spaced points
    expect = (3 - 1.5) / np.std([0, 1, 2, 3], ddof=1)
    assert math.isclose(b["basis_z"][3], expect, rel_tol=1e-9)


def test_decay_recursion():
    f = decay(np.array([1.0, 0.0, 0.0, -2.0]), tau_s=60)
    a = math.exp(-1 / 60)
    np.testing.assert_allclose(f, [1, a, a * a, a**3 - 2])


def test_large_trade_threshold_uses_previous_day_only(trades):
    thr = daily_thresholds(trades, 0.999)
    day0 = trades["ts"].min().date()
    assert day0 not in thr["date"].to_list()            # no threshold on the first day
    q_day0 = trades.filter(pl.col("ts").dt.date() == day0)["quantity"].quantile(
        0.999, interpolation="linear")
    assert thr.filter(pl.col("date") == day0 + dt.timedelta(days=1))["threshold"][0] == q_day0

    grid = one_second_bars(trades)["ts"]
    rev = large_trade_reversal(trades, grid)
    first_day = rev.filter(pl.col("ts").dt.date() == day0)
    assert first_day["large_rev"].null_count() == first_day.height
    later = rev.filter(pl.col("ts").dt.date() > day0)
    assert later["large_rev"].null_count() == 0
    assert (later["large_x"].abs() > 0).sum() > 0
