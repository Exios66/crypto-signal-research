"""Where things live: the data root, Binance Vision URLs and local file layout."""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://data.binance.vision/data"

# Our market names -> URL prefix on data.binance.vision (confirmed 2026-12-06).
#   spot:    /data/spot/{daily|monthly}/{dataset}/{SYMBOL}/...
#   futures: /data/futures/um/{daily|monthly}/{dataset}/{SYMBOL}/...   (USD-M)
MARKET_PREFIX = {"spot": "spot", "futures": "futures/um"}
DATASETS = ("aggTrades", "trades", "klines", "bookDepth")  # bookDepth: USD-M futures only
FREQS = ("daily", "monthly")


def data_root() -> Path:
    """Data folder outside the repo. ``QDATA_ROOT`` overrides ``~/quant-data``."""
    return Path(os.environ.get("QDATA_ROOT", "~/quant-data")).expanduser()


def raw_root() -> Path:
    return data_root() / "raw"


def parquet_root() -> Path:
    return data_root() / "parquet"


def derived_root() -> Path:
    return data_root() / "derived"


@dataclass(frozen=True)
class FileSpec:
    """One Binance Vision zip: market, dataset, symbol, period and (for klines) interval."""

    market: str
    dataset: str
    symbol: str
    period: str  # YYYY-MM-DD (daily) or YYYY-MM (monthly)
    freq: str = "daily"
    interval: str | None = None

    def __post_init__(self) -> None:
        if self.market not in MARKET_PREFIX:
            raise ValueError(f"market must be one of {sorted(MARKET_PREFIX)}, got {self.market!r}")
        if self.dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}, got {self.dataset!r}")
        if self.freq not in FREQS:
            raise ValueError(f"freq must be one of {FREQS}, got {self.freq!r}")
        if self.dataset == "bookDepth" and self.market != "futures":
            raise ValueError("bookDepth exists for USD-M futures only")
        if (self.dataset == "klines") != (self.interval is not None):
            raise ValueError("klines need an interval (e.g. '1m'); other datasets take none")

    @property
    def filename(self) -> str:
        middle = self.interval if self.dataset == "klines" else self.dataset
        return f"{self.symbol}-{middle}-{self.period}.zip"

    @property
    def _rel_dir(self) -> str:
        parts = [MARKET_PREFIX[self.market], self.freq, self.dataset, self.symbol]
        if self.interval:
            parts.append(self.interval)
        return "/".join(parts)

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self._rel_dir}/{self.filename}"

    @property
    def checksum_url(self) -> str:
        return self.url + ".CHECKSUM"

    def local_path(self, root: Path | None = None) -> Path:
        return (root or raw_root()) / self._rel_dir / self.filename


def parse_date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def date_range(start: dt.date, end: dt.date) -> Iterator[dt.date]:
    """Inclusive range of calendar days."""
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    d = start
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


def month_range(start: dt.date, end: dt.date) -> Iterator[str]:
    """Inclusive range of months touched by [start, end], as YYYY-MM."""
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield f"{y:04d}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def file_specs(
    market: str,
    dataset: str,
    symbol: str,
    start: dt.date,
    end: dt.date,
    freq: str = "daily",
    interval: str | None = None,
) -> list[FileSpec]:
    periods = (
        [d.isoformat() for d in date_range(start, end)]
        if freq == "daily"
        else list(month_range(start, end))
    )
    return [FileSpec(market, dataset, symbol.upper(), p, freq, interval) for p in periods]


def partition_dir(dataset: str, market: str, symbol: str, date: dt.date | str,
                  root: Path | None = None) -> Path:
    """Hive-style Parquet partition: <root>/<dataset>/market=/symbol=/date=/"""
    date_s = date if isinstance(date, str) else date.isoformat()
    return (root or parquet_root()) / dataset / f"market={market}" / f"symbol={symbol}" / f"date={date_s}"
