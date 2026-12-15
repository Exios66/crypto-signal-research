"""Load trades, bars and the feature table for study days, with the holdout guard.

Research code reaches data through these functions. Asking for a holdout day
raises :class:`csr.config.HoldoutLocked` unless the pre-registration tag exists and
``CSR_OPEN_HOLDOUT=1`` is set.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from csr.config import (
    Study,
    assert_forward_unlocked,
    assert_holdout_unlocked,
    is_forward_day,
    is_holdout_day,
)
from qdata.paths import derived_root, partition_dir

TRADE_COLS = ["agg_trade_id", "ts", "price", "quantity", "side"]


def _guard(days: list[dt.date], study: Study) -> None:
    """Holdout days (by the repository's canonical window, not the loaded config) are locked,
    and so are phase-2 forward days and anything after them."""
    if any(is_holdout_day(d) for d in days):
        assert_holdout_unlocked()
    if any(is_forward_day(d) for d in days):
        assert_forward_unlocked()


def load_trades(market: str, symbol: str, days: list[dt.date], study: Study,
                root: Path | None = None) -> pl.DataFrame:
    _guard(days, study)
    files = []
    for d in days:
        f = partition_dir("aggTrades", market, symbol, d, root) / "part-0.parquet"
        if not f.exists():
            raise FileNotFoundError(f"missing {f}; run `make data`")
        files.append(f)
    return pl.concat([pl.read_parquet(f, columns=TRADE_COLS) for f in files]).sort(
        "ts", "agg_trade_id")


def feature_path(segment: str, symbol: str, market: str, root: Path | None = None) -> Path:
    return (root or derived_root()) / "features" / f"segment={segment}" / f"symbol={symbol}" \
        / f"market={market}" / "part-0.parquet"


def load_features(segment: str, symbol: str, market: str, root: Path | None = None) -> pl.DataFrame:
    if segment != "dev":
        assert_holdout_unlocked()
    if segment == "forward":
        assert_forward_unlocked()
    return pl.read_parquet(feature_path(segment, symbol, market, root))
