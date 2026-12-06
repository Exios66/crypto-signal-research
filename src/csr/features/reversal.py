"""H3: reversal after large trades.

A trade is *large* when its quantity is at or above the 99.9th percentile of trade
quantities on the **previous** UTC day (so the threshold never uses same-day or
future trades; the first day of data has no threshold and gets null). Each bar
gets ``x_t = sum of side over large trades in the bar`` and the feature decays it:

    f_t = exp(-1/tau) * f_{t-1} + x_t,      tau = 60 seconds

Expected sign: negative (prices revert after large aggressive trades).
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
from scipy.signal import lfilter


def day_quantile(trades: pl.DataFrame, q: float = 0.999) -> float:
    return float(trades["quantity"].quantile(q, interpolation="linear"))


def daily_thresholds(trades: pl.DataFrame, q: float = 0.999) -> pl.DataFrame:
    """Threshold for each date = quantile q of the previous calendar day's trade sizes."""
    daily = (
        trades.group_by(pl.col("ts").dt.date().alias("date"))
        .agg(pl.col("quantity").quantile(q, interpolation="linear").alias("thr_src"))
        .sort("date")
    )
    return daily.select(
        (pl.col("date") + dt.timedelta(days=1)).alias("date"),
        pl.col("thr_src").alias("threshold"),
    )


def signed_large_counts(trades: pl.DataFrame, threshold: float | None,
                        grid_ts: pl.Series) -> np.ndarray:
    """x_t per grid second: sum of side over trades with quantity >= threshold. NaN if none."""
    if threshold is None or not math.isfinite(threshold):
        return np.full(grid_ts.len(), np.nan)
    x = (
        trades.filter(pl.col("quantity") >= threshold)
        .group_by(pl.col("ts").dt.truncate("1s").alias("ts"))
        .agg(pl.col("side").cast(pl.Float64).sum().alias("x"))
    )
    return (
        pl.DataFrame({"ts": grid_ts}).join(x, on="ts", how="left")["x"].fill_null(0.0).to_numpy()
    )


def decay(x: np.ndarray, tau_s: float = 60.0) -> np.ndarray:
    """f_t = exp(-1/tau) f_{t-1} + x_t, with NaN x treated as 0 and NaN kept in the output."""
    x = np.asarray(x, float)
    missing = ~np.isfinite(x)
    f = lfilter([1.0], [1.0, -math.exp(-1.0 / tau_s)], np.where(missing, 0.0, x))
    return np.where(missing, np.nan, f)


def large_trade_reversal(trades: pl.DataFrame, grid_ts: pl.Series, q: float = 0.999,
                         tau_s: float = 60.0) -> pl.DataFrame:
    """Multi-day convenience version: thresholds from each previous day, then decay."""
    thr = dict(daily_thresholds(trades, q).iter_rows())
    grid_dates = grid_ts.dt.date()
    x = np.full(grid_ts.len(), np.nan)
    for d in grid_dates.unique().sort():
        mask = (grid_dates == d).to_numpy()
        day_trades = trades.filter(pl.col("ts").dt.date() == d)
        x[mask] = signed_large_counts(day_trades, thr.get(d), grid_ts.filter(pl.Series(mask)))
    return pl.DataFrame({"ts": grid_ts, "large_x": x, "large_rev": decay(x, tau_s)}).with_columns(
        pl.col("large_x").fill_nan(None), pl.col("large_rev").fill_nan(None)
    )
