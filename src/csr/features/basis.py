"""H2: futures-spot basis.

    basis(t)   = log(futures last) - log(spot last)
    basis_z(t) = (basis(t) - mean) / std     over the trailing window (default 3600 bars)

Expected sign: negative on futures returns (a rich future cheapens toward spot).

When either market's bar is ``stale`` (no trade for over 60 s), ``basis_z`` is
null: one side's price is a carried-forward value, not a quote.
"""

from __future__ import annotations

import polars as pl


def basis_features(spot: pl.DataFrame, fut: pl.DataFrame, window: int = 3600,
                   min_periods: int = 600) -> pl.DataFrame:
    def cols(df: pl.DataFrame, name: str) -> list:
        stale = pl.col("stale") if "stale" in df.columns else pl.lit(False)
        return ["ts", pl.col("last").alias(f"{name}_last"), stale.alias(f"{name}_stale")]

    df = (
        spot.select(cols(spot, "spot"))
        .join(fut.select(cols(fut, "fut")), on="ts", how="inner")
        .sort("ts")
        .with_columns((pl.col("fut_last").log() - pl.col("spot_last").log()).alias("basis"))
    )
    m = pl.col("basis").rolling_mean(window, min_samples=min_periods)
    sd = pl.col("basis").rolling_std(window, min_samples=min_periods)
    return df.select(
        "ts",
        "basis",
        pl.when((sd > 0) & ~pl.col("spot_stale") & ~pl.col("fut_stale"))
        .then((pl.col("basis") - m) / sd).otherwise(None).alias("basis_z"),
    )
