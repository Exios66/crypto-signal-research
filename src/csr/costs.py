"""Half-spread estimates from trades alone (no quote data).

Two estimators, both on development days only:

* **Bounce estimator** (primary). A buyer-initiated trade fills at the ask and a
  seller-initiated trade at the bid. For consecutive aggTrades of opposite side
  less than ``max_gap_ms`` apart, ``p_buy - p_sell`` estimates the quoted spread
  at that moment. The half spread is half its median, as a fraction of price.
* **Roll (1984)** (cross-check): ``s = 2 sqrt(-cov(dp_t, dp_{t-1}))`` from trade
  price changes; undefined (NaN) when the autocovariance is positive.

Both are rough: at the touch, BTC and ETH spreads are often one tick, and the
bounce estimator then returns about one tick. The pre-registered cost is
taker fee + this half spread, and robustness repeats everything with costs doubled.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def bounce_half_spread(trades: pl.DataFrame, max_gap_ms: float = 100.0) -> dict[str, float]:
    """Median half spread (fraction of price) from opposite-side trade pairs."""
    t = trades.sort("ts", "agg_trade_id") if "agg_trade_id" in trades.columns else trades.sort("ts")
    p = t["price"].to_numpy()
    s = t["side"].to_numpy().astype(np.int64)
    ts = t["ts"].dt.epoch("ns").to_numpy()
    if p.size < 2:
        return {"half_spread": float("nan"), "n_pairs": 0}
    flip = (s[1:] != s[:-1]) & ((ts[1:] - ts[:-1]) <= max_gap_ms * 1e6)
    buy_px = np.where(s[1:] > 0, p[1:], p[:-1])
    sell_px = np.where(s[1:] > 0, p[:-1], p[1:])
    mid = 0.5 * (buy_px + sell_px)
    hs = 0.5 * (buy_px - sell_px)[flip] / mid[flip]
    if hs.size == 0:
        return {"half_spread": float("nan"), "n_pairs": 0}
    return {"half_spread": float(np.median(hs)), "n_pairs": int(hs.size)}


def roll_half_spread(prices: np.ndarray) -> float:
    """Roll (1984) half spread as a fraction of the mean price; NaN if covariance >= 0."""
    p = np.asarray(prices, float)
    dp = np.diff(p)
    if dp.size < 3:
        return float("nan")
    c = np.cov(dp[1:], dp[:-1])[0, 1]
    return float(np.sqrt(-c) / p.mean()) if c < 0 else float("nan")
