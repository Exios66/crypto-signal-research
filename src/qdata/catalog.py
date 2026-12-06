"""DuckDB views over the Parquet partitions, plus a data-quality report.

    python -m qdata.catalog [--report reports/data_quality.md]

Views (one per dataset folder found under the Parquet root): ``aggTrades``,
``trades``, ``klines_1m`` ... each with hive columns ``market``, ``symbol``, ``date``.

Quality checks for trade datasets, per market / symbol / date:
  * rows per day
  * gaps longer than 60 seconds between consecutive trades
  * duplicate trade ids
  * price jumps over 5% between consecutive trades
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from collections.abc import Collection
from pathlib import Path

import duckdb
import polars as pl

from qdata.paths import parquet_root

log = logging.getLogger("qdata.catalog")

GAP_SECONDS = 60
JUMP_PCT = 0.05


def _ident(name: str) -> str:
    """Quote a SQL identifier (DDL takes no bound parameters)."""
    return '"' + name.replace('"', '""') + '"'


def _literal(text: str) -> str:
    """Quote a SQL string literal."""
    return "'" + text.replace("'", "''") + "'"


def connect(root: Path | None = None, database: str = ":memory:") -> duckdb.DuckDBPyConnection:
    """Open DuckDB and create one view per dataset folder under the Parquet root."""
    root = root or parquet_root()
    con = duckdb.connect(database)
    if root.exists():
        for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if not any(ds_dir.rglob("*.parquet")):
                continue
            glob = (ds_dir / "**" / "*.parquet").as_posix()
            con.execute(
                f"CREATE OR REPLACE VIEW {_ident(ds_dir.name)} AS "
                f"SELECT * FROM read_parquet({_literal(glob)}, hive_partitioning = true, "
                f"hive_types = {{'date': DATE}})"
            )
    return con


def query_pl(con: duckdb.DuckDBPyConnection, sql: str, params=None) -> pl.DataFrame:
    """Run SQL and return a polars DataFrame (via Arrow; works on DuckDB 1.x and 2.x)."""
    rel = con.sql(sql, params=params)
    table = rel.to_arrow_table() if hasattr(rel, "to_arrow_table") else rel.arrow()
    return pl.from_arrow(table)


def views(con: duckdb.DuckDBPyConnection) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT view_name FROM duckdb_views() WHERE NOT internal ORDER BY 1").fetchall()]


DAY_SQL = """
WITH t AS (
    SELECT ts, price, {id_col} AS id,
           epoch_ns(ts) - lag(epoch_ns(ts)) OVER w AS dt_ns,
           price / lag(price) OVER w - 1 AS ret
    FROM {view}
    WHERE market = $market AND symbol = $symbol AND date = $date
    WINDOW w AS (ORDER BY ts, {id_col})
)
SELECT count(*) AS rows,
       min(ts) AS first_ts,
       max(ts) AS last_ts,
       arg_min(price, (ts, id)) AS first_price,
       arg_max(price, (ts, id)) AS last_price,
       count(*) FILTER (WHERE dt_ns > {gap} * 1e9) AS gaps,
       coalesce(max(dt_ns) / 1e9, 0) AS max_gap_s,
       count(*) - count(DISTINCT id) AS duplicate_ids,
       count(*) FILTER (WHERE abs(ret) > {jump}) AS jumps
FROM t
"""


def quality_report(con: duckdb.DuckDBPyConnection, view: str = "aggTrades",
                   id_col: str = "agg_trade_id", days: Collection[dt.date] | None = None) -> pl.DataFrame:
    """One row per market/symbol/date with row counts and data-quality flags.

    ``days`` restricts the report to those dates (e.g. development days only).

    Runs one day at a time (a window over months of trades does not fit in memory)
    and carries the previous day's last trade, so a gap or jump across midnight is
    counted on the later day.
    """
    gap_col, jump_col = f"gaps_gt_{GAP_SECONDS}s", f"jumps_gt_{int(JUMP_PCT * 100)}pct"
    keys = con.sql(f"SELECT DISTINCT market, symbol, date FROM {_ident(view)} ORDER BY ALL").fetchall()
    if days is not None:
        keys = [k for k in keys if k[2] in days]
    sql = DAY_SQL.format(view=_ident(view), id_col=_ident(id_col), gap=GAP_SECONDS, jump=JUMP_PCT)
    rows, prev = [], {}
    for market, symbol, date in keys:
        r = query_pl(con, sql, {"market": market, "symbol": symbol, "date": date}).row(0, named=True)
        gaps, max_gap, jumps = r["gaps"], r["max_gap_s"], r["jumps"]
        p = prev.get((market, symbol))
        if p is not None and r["rows"]:
            dt_s = (r["first_ts"] - p["last_ts"]).total_seconds()
            gaps += dt_s > GAP_SECONDS
            max_gap = max(max_gap, dt_s)
            jumps += abs(r["first_price"] / p["last_price"] - 1) > JUMP_PCT
        prev[(market, symbol)] = r
        rows.append({"market": market, "symbol": symbol, "date": date, "rows": r["rows"],
                     "first_ts": r["first_ts"], "last_ts": r["last_ts"], gap_col: gaps,
                     "max_gap_s": float(max_gap), "duplicate_ids": r["duplicate_ids"],
                     jump_col: jumps})
    return pl.DataFrame(rows)


def flag_issues(report: pl.DataFrame) -> pl.DataFrame:
    """Rows of the report with any problem worth a look."""
    gap_col = f"gaps_gt_{GAP_SECONDS}s"
    jump_col = f"jumps_gt_{int(JUMP_PCT * 100)}pct"
    return report.filter(
        (pl.col(gap_col) > 0) | (pl.col("duplicate_ids") > 0) | (pl.col(jump_col) > 0)
    )


def to_markdown(df: pl.DataFrame) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.iter_rows():
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)


def write_report(con: duckdb.DuckDBPyConnection, out: Path,
                 days: Collection[dt.date] | None = None) -> None:
    parts = ["# Data-quality report", "",
             "Derived counts only; no raw Binance data. "
             "Contains data from Binance Vision, CC BY-NC-SA 4.0.", ""]
    for view, id_col in (("aggTrades", "agg_trade_id"), ("trades", "trade_id")):
        if view not in views(con):
            continue
        rep = quality_report(con, view, id_col, days).drop(["first_ts", "last_ts"])
        issues = flag_issues(rep)
        parts += [f"## {view}", "",
                  f"{rep.height} market-symbol-days; {issues.height} with a flag.", "",
                  "### Days with flags", "", to_markdown(issues) if issues.height else "None.", "",
                  "### All days", "", to_markdown(rep), ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, help=f"parquet root (default {parquet_root()})")
    p.add_argument("--report", type=Path, default=Path("reports/data_quality.md"))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    con = connect(args.root)
    log.info("views: %s", views(con))
    write_report(con, args.report)
    log.info("wrote %s", args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
