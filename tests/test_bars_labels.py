import datetime as dt
import math

import numpy as np
import polars as pl

from csr.bars import one_second_bars
from csr.labels import forward_returns, label_end

T0 = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)


def _trades(rows):
    return pl.DataFrame(
        {"agg_trade_id": list(range(len(rows))),
         "ts": [T0 + dt.timedelta(seconds=s) for s, *_ in rows],
         "price": [p for _, p, _, _ in rows],
         "quantity": [q for _, _, q, _ in rows],
         "side": [sd for *_, sd in rows]}
    ).with_columns(pl.col("ts").cast(pl.Datetime("ns", "UTC")), pl.col("side").cast(pl.Int8))


def test_bars_aggregate_and_fill():
    tr = _trades([(0.1, 100.0, 1.0, 1), (0.9, 102.0, 3.0, -1), (2.5, 101.0, 2.0, 1)])
    b = one_second_bars(tr, T0, T0 + dt.timedelta(seconds=4))
    assert b.height == 4
    assert b["last"].to_list() == [102.0, 102.0, 101.0, 101.0]
    assert b["vwap"][0] == (100 * 1 + 102 * 3) / 4
    assert b["vwap"][1] == 102.0          # empty second: vwap carries last price
    assert b["buy_vol"].to_list() == [1.0, 0.0, 2.0, 0.0]
    assert b["sell_vol"].to_list() == [3.0, 0.0, 0.0, 0.0]
    assert b["n_trades"].to_list() == [2, 0, 1, 0]
    assert b["has_trade"].to_list() == [True, False, True, False]


def test_default_grid_is_whole_days(trades):
    b = one_second_bars(trades)
    assert b.height == 3 * 86_400
    assert b["ts"][0] == T0


def test_forward_returns():
    tr = _trades([(0, 100.0, 1.0, 1), (1, 110.0, 1.0, 1), (2, 121.0, 1.0, 1)])
    b = one_second_bars(tr, T0, T0 + dt.timedelta(seconds=3))
    lab = forward_returns(b, [1, 2])
    assert math.isclose(lab["ret_1s"][0], math.log(1.1))
    assert math.isclose(lab["ret_2s"][0], math.log(1.21))
    assert lab["ret_1s"][2] is None and lab["ret_2s"][1] is None


def test_label_end():
    assert label_end(np.array([0]), 300)[0] == 301 * 10**9


def test_skip_one_bar_label():
    bars = pl.DataFrame({
        "ts": pl.datetime_range(T0, T0 + dt.timedelta(seconds=5), "1s", time_unit="ns",
                                time_zone="UTC", eager=True),
        "last": [100.0, 101.0, 103.0, 102.0, 104.0, 105.0],
    })
    out = forward_returns(bars, [2], skip=1)
    got = out["ret_2s_skip1"].to_list()
    assert math.isclose(got[0], math.log(102 / 101))   # enter at bar 1, exit at bar 3
    assert math.isclose(got[2], math.log(105 / 102))
    assert got[3] is None and got[4] is None and got[5] is None
    assert label_end(np.array([0]), 2, skip=1)[0] == 4 * 1_000_000_000
