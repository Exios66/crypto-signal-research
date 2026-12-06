"""Shared synthetic data. No Binance files are used or stored in tests."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

DAY0 = dt.date(2026, 11, 1)


def make_trades(n_days: int = 3, per_day: int = 20_000, seed: int = 0, start: dt.date = DAY0,
                price0: float = 50_000.0) -> pl.DataFrame:
    """Random-walk trades over whole UTC days, with random sides and log-normal sizes."""
    rng = np.random.default_rng(seed)
    t0 = int(dt.datetime.combine(start, dt.time(), dt.UTC).timestamp() * 1e9)
    n = n_days * per_day
    ts = np.sort(rng.integers(t0, t0 + n_days * 86_400 * 10**9, n))
    side = rng.choice([-1, 1], n).astype(np.int8)
    price = price0 * np.exp(np.cumsum(rng.normal(0, 1e-4, n) + 2e-5 * side))
    qty = rng.lognormal(-3, 1.2, n)
    return pl.DataFrame({
        "agg_trade_id": np.arange(n, dtype=np.int64),
        "ts": pl.Series(ts).cast(pl.Datetime("ns", "UTC")),
        "price": price,
        "quantity": qty,
        "side": side,
    })


@pytest.fixture
def trades() -> pl.DataFrame:
    return make_trades()
