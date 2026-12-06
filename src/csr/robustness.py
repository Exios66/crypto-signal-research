"""Pre-registered robustness cuts that are not already columns of the main tables.

* **Volatility tercile.** Days are ranked by realized volatility (from 1-minute log
  returns of the last price) within each symbol x market and split into terciles;
  mean daily IC is reported per tercile.
* By day, BTC vs ETH, spot vs futures, costs doubled and the skip-one-bar label are
  columns of ``<segment>_daily_ic.csv``, ``<segment>_ic.csv`` and the strategy tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from csr.config import Study
from csr.data import feature_path


def daily_realized_vol(features: pl.DataFrame) -> pl.DataFrame:
    """Per date: sqrt(sum of squared 1-minute log returns of the last price)."""
    return (
        features.select("ts", "date", "last")
        .filter(pl.col("ts").dt.second() == 0)
        .sort("ts")
        .with_columns(pl.col("last").log().diff().over("date").alias("r"))
        .group_by("date")
        .agg((pl.col("r") ** 2).sum().sqrt().alias("realized_vol"))
        .sort("date")
    )


def vol_terciles(study: Study, segment: str) -> pl.DataFrame:
    """Realized vol and its tercile (1 = calmest) per symbol x market x date."""
    parts = []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            f = pl.read_parquet(feature_path(segment, sym, mkt), columns=["ts", "date", "last"])
            rv = daily_realized_vol(f)
            rank = rv["realized_vol"].rank("ordinal").to_numpy()
            tercile = np.minimum(3, 1 + (3 * (rank - 1)) // len(rank)).astype(np.int8)
            parts.append(rv.with_columns(pl.lit(sym).alias("symbol"), pl.lit(mkt).alias("market"),
                                         pl.Series("vol_tercile", tercile)))
    return pl.concat(parts).select("symbol", "market", "date", "realized_vol", "vol_tercile")


def ic_by_vol_tercile(daily_ic: pl.DataFrame, vol: pl.DataFrame) -> pl.DataFrame:
    return (
        daily_ic.filter(pl.col("label") == "ret")
        .with_columns(pl.col("date").cast(pl.Date))
        .join(vol, on=["symbol", "market", "date"], how="inner")
        .group_by("symbol", "market", "horizon_s", "model", "vol_tercile")
        .agg(pl.col("ic").mean().alias("mean_ic"), pl.len().alias("n_days"))
        .sort("symbol", "market", "horizon_s", "model", "vol_tercile")
    )


def run(study: Study, segment: str, results: Path) -> pl.DataFrame:
    vol = vol_terciles(study, segment)
    vol.write_csv(results / f"{segment}_realized_vol.csv", float_precision=8)
    out = ic_by_vol_tercile(pl.read_csv(results / f"{segment}_daily_ic.csv", try_parse_dates=True), vol)
    out.write_csv(results / f"{segment}_ic_by_vol.csv", float_precision=6)
    return out
