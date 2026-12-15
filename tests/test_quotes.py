"""Quote proxies: hand-checked values, carry across midnight, no look-ahead."""

import datetime as dt

import numpy as np
import polars as pl

from csr.quotes import last_quotes, quote_proxies
from tests.conftest import make_trades

T0 = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)


def _trades(rows):
    """rows: (seconds after T0, price, side)."""
    return pl.DataFrame({
        "agg_trade_id": np.arange(len(rows), dtype=np.int64),
        "ts": [T0 + dt.timedelta(seconds=s) for s, _, _ in rows],
        "price": [float(p) for _, p, _ in rows],
        "quantity": [1.0] * len(rows),
        "side": np.array([s for _, _, s in rows], dtype=np.int8),
    }).with_columns(pl.col("ts").cast(pl.Datetime("ns", "UTC")))


def test_hand_values():
    tr = _trades([(0.1, 100, -1), (0.5, 101, 1), (0.9, 99, -1),   # second 0
                  (2.2, 102, 1), (2.7, 103, 1),                   # second 2: buys only
                  (3.5, 98, -1)])                                 # second 3
    q = quote_proxies(tr, T0, T0 + dt.timedelta(seconds=5))
    assert q.height == 5
    assert q["bid"].to_list() == [99.0, 99.0, 99.0, 98.0, 98.0]          # last sell, carried
    assert q["ask"].to_list() == [101.0, 101.0, 103.0, 103.0, 103.0]     # last buy, carried
    assert q["min_sell"].to_list() == [99.0, None, None, 98.0, None]
    assert q["max_buy"].to_list() == [101.0, None, 103.0, None, None]
    assert last_quotes(q) == (98.0, 103.0)


def test_carry_from_previous_day():
    tr = _trades([(3.0, 100, 1)])
    q = quote_proxies(tr, T0, T0 + dt.timedelta(seconds=5), bid_before=95.0, ask_before=96.0)
    assert q["bid"].to_list() == [95.0] * 5
    assert q["ask"].to_list() == [96.0, 96.0, 96.0, 100.0, 100.0]
    q0 = quote_proxies(tr, T0, T0 + dt.timedelta(seconds=5))
    assert q0["bid"].null_count() == 5 and q0["ask"][0] is None


def test_no_look_ahead():
    """Scrambling trades after second k leaves every proxy up to bar k - 1 unchanged."""
    tr = make_trades(1, 3000, seed=4)
    start, end = T0, T0 + dt.timedelta(days=1)
    q = quote_proxies(tr, start, end)
    k = 40_000
    cut = start + dt.timedelta(seconds=k)
    late = tr.filter(pl.col("ts") >= cut)
    rng = np.random.default_rng(0)
    scrambled = pl.concat([tr.filter(pl.col("ts") < cut), late.with_columns(
        pl.Series("price", rng.permutation(late["price"].to_numpy())),
        pl.Series("side", rng.permutation(late["side"].to_numpy())))])
    q2 = quote_proxies(scrambled, start, end)
    assert q.head(k).equals(q2.head(k))
    assert not q.equals(q2)
