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


def test_stale_bars_null_labels_across_an_outage():
    # trades at 0 s and 1 s, then nothing until 200 s. Bar 61 ends at 62 s, more than
    # 60 s after the last trade (in second 1), so bars 61..199 are stale.
    tr = _trades([(0, 100.0, 1.0, 1), (1, 101.0, 1.0, 1), (200, 150.0, 1.0, 1), (201, 151.0, 1.0, 1)])
    b = one_second_bars(tr, T0, T0 + dt.timedelta(seconds=210))
    assert not b["stale"][60] and b["stale"][61] and b["stale"][199] and not b["stale"][200]
    lab = forward_returns(b, [1, 300])
    assert lab["ret_1s"][0] is not None             # 0 -> 1, no stale bar
    assert lab["ret_1s"][60] is None                # ends on the first stale bar
    assert lab["ret_1s"][150] is None               # starts on a stale bar
    assert lab["ret_1s"][200] is not None           # after the outage
    assert lab["ret_1s"][199] is None               # starts on the last stale bar


def test_skip_one_bar_label():
    tr = _trades([(0, 100.0, 1.0, 1), (1, 110.0, 1.0, 1), (2, 121.0, 1.0, 1), (3, 133.1, 1.0, 1)])
    b = one_second_bars(tr, T0, T0 + dt.timedelta(seconds=4))
    lab = forward_returns(b, [1, 2], skip=1)
    assert math.isclose(lab["ret_1s_skip1"][0], math.log(121 / 110))
    assert math.isclose(lab["ret_2s_skip1"][0], math.log(133.1 / 110))
    assert lab["ret_2s_skip1"][1] is None
    assert label_end(np.array([0]), 2, skip=1)[0] == 4 * 10**9


def test_previous_day_seeds_price_and_staleness():
    late = T0 + dt.timedelta(seconds=10)
    tr = _trades([(10, 100.0, 1.0, 1)])
    b = one_second_bars(tr, T0, T0 + dt.timedelta(seconds=12),
                        last_trade_before=T0 - dt.timedelta(seconds=5), last_price_before=99.0)
    assert b["last"][0] == 99.0 and not b["stale"][0]
    assert b.filter(pl.col("ts") == late)["last"][0] == 100.0
    fresh = one_second_bars(tr, T0, T0 + dt.timedelta(seconds=12))
    assert fresh["last"][0] is None and fresh["stale"][0]
