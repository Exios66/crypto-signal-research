"""1-second bars from aggTrades.

Convention (used everywhere downstream): the bar stamped ``ts`` covers trades in
``[ts, ts + 1s)``. Its values are known at ``ts + 1s``, the end of the bar, and
that is the moment a decision on row ``ts`` is made. Seconds with no trades are
kept: volumes and count are 0, ``last`` and ``vwap`` carry the previous last price.

A bar is ``stale`` when, at its decision time (the end of the bar), no trade has
printed for more than ``stale_s`` seconds (default 60, the data-quality gap
threshold), or none has printed yet. With bars stamped at whole seconds this is
``ts - (second of last trade) >= stale_s``: the elapsed time at ``ts + 1s`` is then
strictly more than ``stale_s``. Exchange
outages (e.g. USD-M futures, 2026-10-27 00:02:46-00:30:05 UTC) show up as runs of
stale bars; labels whose window touches one are set to null downstream.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

BAR_COLUMNS = ["ts", "last", "vwap", "buy_vol", "sell_vol", "volume", "n_trades", "has_trade",
               "stale"]
STALE_S = 60
NS = pl.Datetime("ns", "UTC")


def _day_bounds(trades: pl.DataFrame) -> tuple[dt.datetime, dt.datetime]:
    d0 = trades["ts"].min().date()
    d1 = trades["ts"].max().date() + dt.timedelta(days=1)
    tz = dt.UTC
    return (dt.datetime.combine(d0, dt.time(), tz), dt.datetime.combine(d1, dt.time(), tz))


def one_second_bars(
    trades: pl.DataFrame,
    start: dt.datetime | None = None,
    end: dt.datetime | None = None,
    stale_s: int = STALE_S,
    last_trade_before: dt.datetime | None = None,
    last_price_before: float | None = None,
) -> pl.DataFrame:
    """Aggregate trades (ts, price, quantity, side) to a complete 1-second grid on [start, end).

    Defaults to whole UTC days covering the trades. ``last_trade_before`` is the time
    of the last trade before ``start`` and ``last_price_before`` its price (from the
    previous day), so the price and staleness carry across midnight.
    """
    if start is None or end is None:
        s, e = _day_bounds(trades)
        start, end = start or s, end or e
    order = ["ts", "agg_trade_id"] if "agg_trade_id" in trades.columns else ["ts"]
    t = trades.sort(order).with_columns(pl.col("ts").dt.truncate("1s").alias("sec"))
    agg = t.group_by("sec", maintain_order=True).agg(
        pl.col("price").last().alias("last"),
        ((pl.col("price") * pl.col("quantity")).sum() / pl.col("quantity").sum()).alias("vwap"),
        pl.col("quantity").filter(pl.col("side") > 0).sum().alias("buy_vol"),
        pl.col("quantity").filter(pl.col("side") < 0).sum().alias("sell_vol"),
        pl.len().cast(pl.Int64).alias("n_trades"),
    )
    grid = pl.DataFrame({
        "ts": pl.datetime_range(start, end, "1s", closed="left", time_unit="ns",
                                time_zone="UTC", eager=True)
    })
    bars = (
        grid.join(agg.rename({"sec": "ts"}), on="ts", how="left")
        .with_columns(
            pl.col("n_trades").fill_null(0),
            pl.col("buy_vol").fill_null(0.0),
            pl.col("sell_vol").fill_null(0.0),
        )
        .with_columns(
            pl.col("last").forward_fill().fill_null(
                pl.lit(last_price_before, dtype=pl.Float64)),
            (pl.col("n_trades") > 0).alias("has_trade"),
            (pl.col("buy_vol") + pl.col("sell_vol")).alias("volume"),
        )
        .with_columns(pl.col("vwap").fill_null(pl.col("last")))
        .with_columns(
            pl.when(pl.col("has_trade")).then(pl.col("ts")).otherwise(None)
            .forward_fill().alias("_last_trade")
        )
    )
    if last_trade_before is not None:
        carried = pl.lit(last_trade_before).cast(NS).dt.truncate("1s")
        bars = bars.with_columns(pl.col("_last_trade").fill_null(carried))
    bars = bars.with_columns(
        (pl.col("_last_trade").is_null()
         | ((pl.col("ts") - pl.col("_last_trade")) >= dt.timedelta(seconds=stale_s))).alias("stale")
    )
    return bars.select(BAR_COLUMNS)


def assert_regular_grid(bars: pl.DataFrame) -> None:
    """Rows must be consecutive seconds, or row shifts would not be time shifts."""
    d = bars["ts"].diff().drop_nulls().unique()
    if d.len() and not (d.len() == 1 and d[0] == dt.timedelta(seconds=1)):
        raise ValueError(f"bars are not a regular 1-second grid: steps {d.to_list()[:5]}")
