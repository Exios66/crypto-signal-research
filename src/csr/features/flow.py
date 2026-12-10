"""H1: order-flow imbalance.

    imb_w(t) = (sum buy_vol - sum sell_vol) / (sum buy_vol + sum sell_vol)

over the w bars ending at t (inclusive). With no volume in the window the
imbalance is 0. Expected sign: positive (continuation).

Empty windows are detected with an integer count of bars that had volume, not by
testing the float sum, because rolling float sums leave ~1e-17 residues that would
turn "no trades" into an imbalance of +-1.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def flow_col(w: int) -> str:
    return f"flow_{w}s"


def flow_imbalance(bars: pl.DataFrame, windows: list[int]) -> pl.DataFrame:
    active = ((pl.col("buy_vol") + pl.col("sell_vol")) > 0).cast(pl.Int64)
    exprs = []
    for w in windows:
        b = pl.col("buy_vol").rolling_sum(w, min_samples=1)
        s = pl.col("sell_vol").rolling_sum(w, min_samples=1)
        n = active.rolling_sum(w, min_samples=1)
        exprs.append(pl.when(n > 0).then((b - s) / (b + s)).otherwise(0.0).alias(flow_col(w)))
    return bars.select("ts", *exprs)


def flow_imbalance_np(buy: np.ndarray, sell: np.ndarray, w: int) -> np.ndarray:
    """Reference NumPy version: each window summed directly, oldest bar first.

    The window sums are built by adding the w shifted copies in order (vectorized over
    rows, sequential over the window), which is the same order of additions as the C
    module's inner loop, so the two agree bit for bit.
    """
    buy = np.asarray(buy, dtype=np.float64)
    sell = np.asarray(sell, dtype=np.float64)
    n = buy.size
    pb = np.concatenate([np.zeros(w - 1), buy])
    ps = np.concatenate([np.zeros(w - 1), sell])
    b = np.zeros(n)
    s = np.zeros(n)
    for k in range(w):
        b += pb[k:k + n]
        s += ps[k:k + n]
    tot = b + s
    out = np.zeros(n)
    np.divide(b - s, tot, out=out, where=tot > 0)
    return out
