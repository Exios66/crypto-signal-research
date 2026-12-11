"""Build the feature table: 1-second bars, labels and every feature, per symbol and market.

Bars and large-trade counts are built one UTC day at a time (a day of trades fits
in memory comfortably), then concatenated so rolling windows and the decay run
across midnight. The price and the time of the last trade are carried from one day
to the next, so the first bars of a day are neither empty nor wrongly stale.

The holdout build starts from the last development day as warm-up, so rolling
state and the large-trade threshold come from data before the holdout; warm-up
rows are dropped before writing.
"""

from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import polars as pl

from csr import bars as bars_mod
from csr.config import Study
from csr.data import feature_path, load_trades
from csr.features.basis import basis_features
from csr.features.flow import flow_imbalance
from csr.features.reversal import day_quantile, decay, signed_large_counts
from csr.labels import forward_returns

log = logging.getLogger("csr.features")


def build_market(study: Study, market: str, symbol: str, days: list[dt.date],
                 warmup: dt.date | None) -> pl.DataFrame:
    """Bars, labels (plain and skip-one-bar), flow and large-trade features for one market."""
    f = study["features"]
    all_days = ([warmup] if warmup else []) + days
    bar_parts, x_parts = [], []
    prev_thr = prev_ts = prev_px = None
    for d in all_days:
        trades = load_trades(market, symbol, [d], study)
        start = dt.datetime.combine(d, dt.time(), dt.UTC)
        b = bars_mod.one_second_bars(trades, start, start + dt.timedelta(days=1),
                                     last_trade_before=prev_ts, last_price_before=prev_px)
        x_parts.append(signed_large_counts(trades, prev_thr, b["ts"]))
        prev_thr = day_quantile(trades, f["large_trade_quantile"])
        if trades.height:
            prev_ts, prev_px = trades["ts"][-1], float(trades["price"][-1])
        bar_parts.append(b)
        log.info("bars %s %s %s: %d trades", market, symbol, d, trades.height)
    bars = pl.concat(bar_parts)
    out = forward_returns(bars, study.horizons)
    out = forward_returns(out, study.horizons, skip=1)
    out = out.with_columns(flow_imbalance(bars, f["flow_windows_s"]).drop("ts"))
    rev = decay(np.concatenate(x_parts), f["large_trade_decay_s"])
    return out.with_columns(pl.Series("large_rev", rev).fill_nan(None))


def build_features(study: Study, segment: str, days: list[dt.date]) -> None:
    """Write ``<data root>/derived/features/segment=/symbol=/market=/part-0.parquet``."""
    prev = days[0] - dt.timedelta(days=1)   # forward days continue past the study window
    warmup = prev if prev >= study.days[0] else None
    f = study["features"]
    for sym in study["data"]["symbols"]:
        per_market = {m: build_market(study, m, sym, days, warmup) for m in study["data"]["markets"]}
        basis = basis_features(per_market["spot"], per_market["futures"],
                               f["basis_zscore_window_s"], f["basis_min_periods_s"])
        for mkt, df in per_market.items():
            df = (
                df.join(basis, on="ts", how="left")
                .with_columns(pl.col("ts").dt.date().alias("date"))
                .filter(pl.col("date").is_in(days))
            )
            out = feature_path(segment, sym, mkt)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(out, compression="zstd")
            log.info("wrote %s (%d rows)", out, df.height)
        del per_market, basis
