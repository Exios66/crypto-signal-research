"""Convert verified Binance Vision zips to partitioned Parquet.

    python -m qdata.to_parquet [--dataset aggTrades] [--market spot] [--symbol BTCUSDT] [--force]

For every raw zip under the data root: read the CSV straight from the zip (nothing
is extracted to disk), detect a header row, cast types, normalize all times to
UTC nanoseconds, add ``side`` (+1 buyer-initiated, -1 seller-initiated), drop
duplicate ids, and write zstd Parquet partitioned as

    <data root>/parquet/<dataset>/market=<m>/symbol=<s>/date=<YYYY-MM-DD>/part-0.parquet

"Buyer is maker" true means the seller crossed the spread (the aggressor was the
seller), so the trade's sign is -1.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import logging
import sys
import zipfile
from pathlib import Path

import polars as pl

from qdata.paths import MARKET_PREFIX, parquet_root, partition_dir, raw_root
from qdata.schemas import (
    BOOL_COLS,
    DATETIME_STR_COLS,
    DROP_COLS,
    FLOAT_COLS,
    ID_COL,
    INT_COLS,
    RAW_COLUMNS,
    TIME_COLS,
    TS_COL,
)
from qdata.timeutil import to_ns_expr

log = logging.getLogger("qdata.to_parquet")


def has_header(first_line: bytes) -> bool:
    """A header row's first field is a name: it contains a letter. Data rows start with an
    id, an epoch time or a "YYYY-MM-DD HH:MM:SS" time, none of which does."""
    first = first_line.split(b",", 1)[0].strip().strip(b'"')
    return any(chr(c).isalpha() for c in first)


def read_csv_bytes(data: bytes, market: str, dataset: str) -> pl.DataFrame:
    """Parse one Binance CSV (bytes) into a typed, normalized DataFrame."""
    names = RAW_COLUMNS[(market, dataset)]
    first_line = data.split(b"\n", 1)[0]
    header = has_header(first_line)
    n_fields = len(first_line.split(b","))
    if n_fields != len(names):
        raise ValueError(
            f"{market}/{dataset}: expected {len(names)} columns, found {n_fields} in {first_line[:120]!r}"
        )
    df = pl.read_csv(
        io.BytesIO(data),
        has_header=False,
        skip_rows=1 if header else 0,
        new_columns=names,
        schema_overrides={c: pl.Utf8 for c in names},
    )
    return normalize(df, dataset)


def normalize(df: pl.DataFrame, dataset: str) -> pl.DataFrame:
    exprs = []
    for c in df.columns:
        if c in DROP_COLS:
            continue
        if c in DATETIME_STR_COLS:
            exprs.append(pl.col(c).str.strip_chars().str.to_datetime(
                "%Y-%m-%d %H:%M:%S", time_unit="ns", time_zone="UTC").alias("ts"))
        elif c in TIME_COLS:
            out = "ts" if c == "timestamp" else c
            exprs.append(to_ns_expr(pl.col(c).cast(pl.Int64)).alias(out))
        elif c in INT_COLS:
            exprs.append(pl.col(c).cast(pl.Int64))
        elif c in FLOAT_COLS:
            exprs.append(pl.col(c).cast(pl.Float64))
        elif c in BOOL_COLS:
            exprs.append(pl.col(c).str.strip_chars().str.to_lowercase().eq("true").alias(c))
        else:
            exprs.append(pl.col(c))
    df = df.select(exprs)
    if "is_buyer_maker" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("is_buyer_maker")).then(-1).otherwise(1).cast(pl.Int8).alias("side")
        )
    return df


def read_zip(path: Path, market: str, dataset: str) -> pl.DataFrame:
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{path.name}: expected one CSV inside, found {members}")
        data = zf.read(members[0])
    return read_csv_bytes(data, market, dataset)


def out_dataset_name(dataset: str, interval: str | None) -> str:
    """Parquet dataset folder: ``aggTrades``, ``trades`` or ``klines_<interval>``."""
    return f"klines_{interval}" if dataset == "klines" else dataset


def write_partitions(df: pl.DataFrame, dataset: str, market: str, symbol: str,
                     root: Path | None = None, force: bool = False,
                     interval: str | None = None, only_date: dt.date | None = None) -> list[Path]:
    """De-duplicate, split by UTC date of the row time column, write one file per date.

    ``only_date`` (set for daily zips) keeps only rows dated to the zip's own day, so a
    stray row stamped just past midnight cannot create, and then block, the next
    day's partition.
    """
    ts = TS_COL[dataset]
    out_ds = out_dataset_name(dataset, interval)
    key = ID_COL[dataset]
    df = df.unique(subset=[key] if isinstance(key, str) else key, keep="first",
                   maintain_order=True).sort(ts)
    df = df.with_columns(pl.col(ts).dt.date().alias("_date"))
    if only_date is not None:
        stray = df.filter(pl.col("_date") != only_date).height
        if stray:
            log.warning("%s %s %s %s: dropped %d row(s) not dated %s", dataset, market, symbol,
                        only_date, stray, only_date)
        df = df.filter(pl.col("_date") == only_date)
    written = []
    for (date,), part in df.group_by("_date", maintain_order=True):
        out_dir = partition_dir(out_ds, market, symbol, date, root)
        out = out_dir / "part-0.parquet"
        if out.exists() and not force:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".parquet.tmp")
        part.drop("_date").write_parquet(tmp, compression="zstd", statistics=True)
        tmp.replace(out)
        written.append(out)
    return written


def iter_raw_zips(raw: Path, dataset: str | None, market: str | None, symbol: str | None):
    """Yield (zip, market, dataset, symbol, interval) for every downloaded, verified zip."""
    for mkt, prefix in MARKET_PREFIX.items():
        if market and mkt != market:
            continue
        base = raw / prefix
        if not base.exists():
            continue
        for z in sorted(base.rglob("*.zip")):
            rel = z.relative_to(base).parts  # freq / dataset / SYMBOL / [interval /] file
            ds, sym = rel[1], rel[2]
            if (dataset and ds != dataset) or (symbol and sym != symbol.upper()):
                continue
            if not z.with_name(z.name + ".CHECKSUM").exists():
                log.warning("skip %s: no verified checksum beside it", z.name)
                continue
            interval = rel[3] if ds == "klines" else None
            yield z, mkt, ds, sym, interval


def zip_date(z: Path) -> dt.date | None:
    """The day a daily zip covers (``SYMBOL-<x>-YYYY-MM-DD.zip``); None for monthly zips."""
    try:
        return dt.date.fromisoformat("-".join(z.stem.rsplit("-", 3)[-3:]))
    except ValueError:
        return None


def expected_partitions_exist(z: Path, out_dataset: str, mkt: str, sym: str, root: Path | None) -> bool:
    """Cheap skip test for daily zips: is the matching date partition already written?"""
    d = zip_date(z)
    return d is not None and (partition_dir(out_dataset, mkt, sym, d, root) / "part-0.parquet").exists()


def convert(dataset: str | None = None, market: str | None = None, symbol: str | None = None,
            raw: Path | None = None, out_root: Path | None = None, force: bool = False) -> int:
    n = 0
    for z, mkt, ds, sym, interval in iter_raw_zips(raw or raw_root(), dataset, market, symbol):
        if not force and expected_partitions_exist(z, out_dataset_name(ds, interval), mkt, sym,
                                                   out_root):
            continue
        df = read_zip(z, mkt, ds)
        written = write_partitions(df, ds, mkt, sym, out_root, force, interval, zip_date(z))
        log.info("%s -> %d partition(s), %d rows", z.name, len(written), df.height)
        n += len(written)
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["aggTrades", "trades", "klines", "bookDepth"])
    p.add_argument("--market", choices=["spot", "futures"])
    p.add_argument("--symbol")
    p.add_argument("--raw", type=Path, help=f"raw root (default {raw_root()})")
    p.add_argument("--out", type=Path, help=f"parquet root (default {parquet_root()})")
    p.add_argument("--force", action="store_true", help="rewrite partitions that exist")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    n = convert(args.dataset, args.market, args.symbol, args.raw, args.out, args.force)
    log.info("wrote %d partition(s)", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
