"""Quote proxies inferred from trades, one row per second (phase 2, PREREGISTRATION_PHASE2.md §2).

Binance Vision has no historical order book, so the passive-order simulator reads the
book's edges off the trades. On the bar stamped ``ts`` (trades in ``[ts, ts + 1s)``):

    bid       last seller-initiated price at or before the end of the bar (carried forward)
    ask       last buyer-initiated price at or before the end of the bar (carried forward)
    min_sell  lowest seller-initiated price inside the bar (null if no seller-initiated trade)
    max_buy   highest buyer-initiated price inside the bar (null if no buyer-initiated trade)

A seller-initiated trade hits the bid, so its price is a bid that existed; likewise a
buyer-initiated trade lifts the ask. ``bid`` and ``ask`` are where a passive order is
posted at the end of the bar; ``min_sell`` and ``max_buy`` decide whether a resting
order is reached during a later bar. Values are known at the end of their bar.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

QUOTE_COLUMNS = ["ts", "bid", "ask", "min_sell", "max_buy"]


def quote_proxies(trades: pl.DataFrame, start: dt.datetime, end: dt.datetime,
                  bid_before: float | None = None, ask_before: float | None = None) -> pl.DataFrame:
    """Quote proxies on the complete 1-second grid ``[start, end)``.

    ``bid_before`` / ``ask_before`` are the last seller- / buyer-initiated prices before
    ``start`` (from the previous day), so the proxies carry across midnight.
    """
    order = ["ts", "agg_trade_id"] if "agg_trade_id" in trades.columns else ["ts"]
    t = trades.sort(order).with_columns(pl.col("ts").dt.truncate("1s").alias("sec"))
    sell, buy = pl.col("side") < 0, pl.col("side") > 0
    agg = t.group_by("sec", maintain_order=True).agg(
        pl.col("price").filter(sell).last().alias("bid"),
        pl.col("price").filter(buy).last().alias("ask"),
        pl.col("price").filter(sell).min().alias("min_sell"),
        pl.col("price").filter(buy).max().alias("max_buy"),
    )
    grid = pl.DataFrame({"ts": pl.datetime_range(start, end, "1s", closed="left", time_unit="ns",
                                                 time_zone="UTC", eager=True)})
    return (
        grid.join(agg.rename({"sec": "ts"}), on="ts", how="left")
        .with_columns(
            pl.col("bid").forward_fill().fill_null(pl.lit(bid_before, dtype=pl.Float64)),
            pl.col("ask").forward_fill().fill_null(pl.lit(ask_before, dtype=pl.Float64)),
        )
        .select(QUOTE_COLUMNS)
    )


def last_quotes(q: pl.DataFrame) -> tuple[float | None, float | None]:
    """The proxies at the end of a day, to carry into the next one."""
    if q.height == 0:
        return None, None
    return q["bid"][-1], q["ask"][-1]
