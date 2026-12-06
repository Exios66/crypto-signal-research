"""Complementary analyses that support, but are not part of, the pre-registered tests.

* **Lead-lag.** Cross-correlation of 1-second log returns between futures and spot,
  ``corr(r_fut[t], r_spot[t + k])`` for lags k in seconds, computed per day and
  averaged. A peak at k > 0 means futures move first. Model-free evidence for H4.
* **Daily activity.** Trades, notional and the longest gap between trades per market and
  day: the data overview.
* **Break-even cost.** For each strategy variant, the one-way cost per unit traded at
  which its total net P&L would be zero: ``sum(gross P&L) / sum(traded notional)``.
  Exact, because cost = traded notional x one-way cost rate.

Written by the ``data``, ``eval``, ``search`` and ``holdout`` steps. None of these
feeds back into a model, a threshold or a variant choice.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from csr.config import Study
from csr.data import feature_path
from qdata import catalog

LAGS_S = list(range(-10, 11))


def _returns(df: pl.DataFrame) -> pl.DataFrame:
    """1-second log returns of the last price; null where either bar is stale."""
    r = pl.col("last").log().diff()
    bad = pl.col("stale") | pl.col("stale").shift(1).fill_null(True)
    return df.sort("ts").select("ts", "date", pl.when(bad).then(None).otherwise(r).alias("r"))


def lagged_corr(x: np.ndarray, y: np.ndarray, lags: list[int]) -> np.ndarray:
    """corr(x[t], y[t + k]) for each lag k over finite pairs (NaN if fewer than 30)."""
    out = np.full(len(lags), np.nan)
    n = len(x)
    for i, k in enumerate(lags):
        a, b = (x[: n - k], y[k:]) if k >= 0 else (x[-k:], y[: n + k])
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 30 and a[ok].std() > 0 and b[ok].std() > 0:
            out[i] = np.corrcoef(a[ok], b[ok])[0, 1]
    return out


def lead_lag(study: Study, segment: str, lags: list[int] = LAGS_S) -> pl.DataFrame:
    """Mean over days of the futures-spot return cross-correlation, per symbol and lag."""
    rows = []
    for sym in study["data"]["symbols"]:
        cols = ["ts", "date", "last", "stale"]
        fut = _returns(pl.read_parquet(feature_path(segment, sym, "futures"), columns=cols))
        spot = _returns(pl.read_parquet(feature_path(segment, sym, "spot"), columns=cols))
        both = fut.join(spot.select("ts", pl.col("r").alias("r_spot")), on="ts", how="inner")
        per_day = []
        for _, g in both.group_by("date", maintain_order=True):
            per_day.append(lagged_corr(g["r"].to_numpy().astype(float),
                                       g["r_spot"].to_numpy().astype(float), lags))
        m = np.nanmean(np.vstack(per_day), axis=0)
        rows += [{"segment": segment, "symbol": sym, "lag_s": k, "corr": float(c)}
                 for k, c in zip(lags, m, strict=True)]
    return pl.DataFrame(rows)


def daily_activity(days: list[dt.date], root: Path | None = None) -> pl.DataFrame:
    """Trades, notional (USDT) and longest gap between trades (s) per market x symbol x day.

    One partition at a time: a window over all ~200 M trades at once does not fit in memory."""
    con = catalog.connect(root)
    sql = """
        SELECT count(*) AS trades, sum(price * quantity) AS notional,
               coalesce(max(gap), 0) / 1e9 AS max_gap_s
        FROM (SELECT price, quantity, epoch_ns(ts) - lag(epoch_ns(ts)) OVER (ORDER BY ts) AS gap
              FROM "aggTrades" WHERE market = $market AND symbol = $symbol AND date = $date)"""
    parts = con.sql('SELECT DISTINCT market, symbol, date FROM "aggTrades" ORDER BY ALL').fetchall()
    rows = []
    for market, symbol, date in parts:
        if date not in days:
            continue
        trades, notional, gap = con.execute(
            sql, {"market": market, "symbol": symbol, "date": date}).fetchone()
        rows.append({"market": market, "symbol": symbol, "date": date, "trades": trades,
                     "notional": notional, "max_gap_s": gap})
    return pl.DataFrame(rows)


def break_even(daily: pl.DataFrame) -> pl.DataFrame:
    """Break-even one-way cost (bps of traded notional) per variant."""
    keys = ["segment", "symbol", "market", "horizon_s", "quantile"]
    return (
        daily.group_by(keys, maintain_order=True)
        .agg((1e4 * pl.col("gross").sum() / pl.col("turnover").sum()).alias("break_even_bps"),
             (1e4 * pl.col("cost_rate").first()).alias("cost_bps"))
        .sort(keys)
    )


def write_lead_lag(study: Study, segment: str, results: Path) -> pl.DataFrame:
    """Write results/lead_lag.csv, keeping rows of the other segment already there."""
    ll = lead_lag(study, segment)
    path = results / "lead_lag.csv"
    if path.exists():
        ll = pl.concat([pl.read_csv(path).filter(pl.col("segment") != segment), ll])
    ll = ll.sort("segment", "symbol", "lag_s")
    ll.write_csv(path, float_precision=6)
    return ll


def write_break_even(segment: str, results: Path) -> pl.DataFrame:
    """Write results/<segment>_break_even.csv from the strategy's daily P&L table."""
    be = break_even(pl.read_csv(results / f"{segment}_strategy_daily.csv"))
    be.write_csv(results / f"{segment}_break_even.csv", float_precision=4)
    return be
