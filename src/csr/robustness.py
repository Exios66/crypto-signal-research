"""Robustness cuts on development days (session 12).

* by day: the daily IC table itself (``dev_daily_ic.csv``)
* by volatility tercile: test days split into terciles of realized volatility of
  1-second log returns (per symbol and market), mean daily IC per tercile
* BTC vs ETH and spot vs futures: mean IC per group across the other dimensions
* bid-ask bounce: IC of the pre-registered sign models on skip-one-bar labels
* costs doubled: ``sharpe_net_2x`` in ``dev_search.csv``
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import polars as pl

from csr.config import Study
from csr.data import feature_path
from csr.evaluate import ic_rows, pred_path

log = logging.getLogger("csr.robustness")


def daily_realized_vol(features: pl.DataFrame) -> pl.DataFrame:
    """sqrt(sum of squared 1-second log returns) per day, ignoring null (stale) seconds."""
    return features.group_by("date").agg(
        (pl.col("ret_1s").pow(2).sum()).sqrt().alias("rv")).sort("date")


def vol_terciles(rv: pl.DataFrame) -> pl.DataFrame:
    """Label each day low / mid / high by the terciles of its realized volatility."""
    q1, q2 = np.quantile(rv["rv"].to_numpy(), [1 / 3, 2 / 3])
    return rv.with_columns(
        pl.when(pl.col("rv") <= q1).then(pl.lit("low"))
        .when(pl.col("rv") <= q2).then(pl.lit("mid"))
        .otherwise(pl.lit("high")).alias("vol_tercile"))


def by_vol_tercile(study: Study, daily_ic: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            f = pl.read_parquet(feature_path("dev", sym, mkt), columns=["date", "ret_1s"])
            terc = vol_terciles(daily_realized_vol(f))
            d = daily_ic.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt))
            parts.append(d.join(terc.select("date", "vol_tercile", "rv"), on="date"))
    return (pl.concat(parts).group_by("symbol", "market", "horizon_s", "model", "vol_tercile")
            .agg(pl.col("ic").mean().alias("mean_ic"), pl.len().alias("n_days"))
            .sort("symbol", "market", "horizon_s", "model", "vol_tercile"))


def by_group(summary: pl.DataFrame) -> pl.DataFrame:
    """Mean IC of each model and horizon by symbol, and by market."""
    sym = summary.group_by("model", "horizon_s", "symbol").agg(pl.col("mean_ic").mean())
    mkt = summary.group_by("model", "horizon_s", "market").agg(pl.col("mean_ic").mean())
    return pl.concat([
        sym.rename({"symbol": "group"}).with_columns(pl.lit("symbol").alias("cut")),
        mkt.rename({"market": "group"}).with_columns(pl.lit("market").alias("cut")),
    ]).select("cut", "group", "model", "horizon_s", "mean_ic").sort("cut", "group", "model",
                                                                    "horizon_s")


def bounce_check(study: Study) -> pl.DataFrame:
    """Sign-model IC on the standard label vs the skip-one-bar label."""
    rows = []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            for h in study.horizons:
                p = pl.read_parquet(pred_path("dev", sym, mkt, h))
                if "y_skip1" not in p.columns:
                    continue
                p = p.select("date", "y", "y_skip1", *[c for c in p.columns
                                                         if c.startswith("sign:")])
                meta = {"symbol": sym, "market": mkt, "horizon_s": h}
                std, _ = ic_rows(study, p, meta, label="y")
                skp, _ = ic_rows(study, p, meta, label="y_skip1")
                for a, b in zip(std, skp, strict=True):
                    rows.append({**meta, "model": a["model"], "mean_ic": a["mean_ic"],
                                 "mean_ic_skip1": b["mean_ic"], "ic_skip1_lo": b["ic_lo"],
                                 "ic_skip1_hi": b["ic_hi"]})
    return pl.DataFrame(rows)


def run(study: Study, results: Path) -> None:
    summary = pl.read_csv(results / "dev_ic.csv")
    daily = pl.read_csv(results / "dev_daily_ic.csv", try_parse_dates=True)
    by_vol_tercile(study, daily).write_csv(results / "robustness_vol_tercile.csv")
    by_group(summary).write_csv(results / "robustness_groups.csv")
    bounce_check(study).write_csv(results / "robustness_bounce.csv")
    log.info("wrote robustness tables to %s", results)
