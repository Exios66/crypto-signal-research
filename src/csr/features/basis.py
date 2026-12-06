"""H2: futures-spot basis.

    basis(t)   = log(futures last) - log(spot last)
    basis_z(t) = (basis(t) - mean) / std     over the trailing window (default 3600 bars)

Expected sign: negative on futures returns (a rich future cheapens toward spot).
"""

from __future__ import annotations

import polars as pl


def basis_features(spot: pl.DataFrame, fut: pl.DataFrame, window: int = 3600,
                   min_periods: int = 600) -> pl.DataFrame:
    df = (
        spot.select("ts", pl.col("last").alias("spot_last"))
        .join(fut.select("ts", pl.col("last").alias("fut_last")), on="ts", how="inner")
        .sort("ts")
        .with_columns((pl.col("fut_last").log() - pl.col("spot_last").log()).alias("basis"))
    )
    m = pl.col("basis").rolling_mean(window, min_samples=min_periods)
    sd = pl.col("basis").rolling_std(window, min_samples=min_periods)
    return df.select(
        "ts",
        "basis",
        pl.when(sd > 0).then((pl.col("basis") - m) / sd).otherwise(None).alias("basis_z"),
    )
