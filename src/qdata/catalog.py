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
import logging
import sys
from pathlib import Path

import duckdb
import polars as pl

from qdata.paths import parquet_root

log = logging.getLogger("qdata.catalog")

GAP_SECONDS = 60
JUMP_PCT = 0.05


def connect(root: Path | None = None, database: str = ":memory:") -> duckdb.DuckDBPyConnection:
    """Open DuckDB and create one view per dataset folder under the Parquet root."""
    root = root or parquet_root()
    con = duckdb.connect(database)
    if root.exists():
        for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            glob = (ds_dir / "**" / "*.parquet").as_posix()
            if not any(ds_dir.rglob("*.parquet")):
                continue
            con.execute(
                f'CREATE OR REPLACE VIEW "{ds_dir.name}" AS '
                f"SELECT * FROM read_parquet('{glob}', hive_partitioning = true, "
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


def quality_report(con: duckdb.DuckDBPyConnection, view: str = "aggTrades",
                   id_col: str = "agg_trade_id") -> pl.DataFrame:
    """One row per market/symbol/date with row counts and data-quality flags."""
    sql = f"""
    WITH t AS (
        SELECT market, symbol, date, ts, price, {id_col} AS id,
               epoch_ns(ts) - lag(epoch_ns(ts)) OVER w AS dt_ns,
               price / lag(price) OVER w - 1 AS ret
        FROM "{view}"
        WINDOW w AS (PARTITION BY market, symbol ORDER BY ts, {id_col})
    ),
    dups AS (
        SELECT market, symbol, date, sum(n - 1) AS duplicate_ids
        FROM (SELECT market, symbol, date, id, count(*) AS n FROM t GROUP BY ALL)
        GROUP BY ALL
    )
    SELECT t.market, t.symbol, t.date,
           count(*) AS rows,
           min(ts) AS first_ts,
           max(ts) AS last_ts,
           count(*) FILTER (WHERE dt_ns > {GAP_SECONDS} * 1e9) AS gaps_gt_{GAP_SECONDS}s,
           coalesce(max(dt_ns) / 1e9, 0) AS max_gap_s,
           any_value(dups.duplicate_ids) AS duplicate_ids,
           count(*) FILTER (WHERE abs(ret) > {JUMP_PCT}) AS jumps_gt_{int(JUMP_PCT * 100)}pct
    FROM t JOIN dups USING (market, symbol, date)
    GROUP BY ALL
    ORDER BY t.market, t.symbol, t.date
    """
    return query_pl(con, sql)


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


def write_report(con: duckdb.DuckDBPyConnection, out: Path) -> None:
    parts = ["# Data-quality report", "",
             "Derived counts only; no raw Binance data. "
             "Contains data from Binance Vision, CC BY-NC-SA 4.0.", ""]
    for view, id_col in (("aggTrades", "agg_trade_id"), ("trades", "trade_id")):
        if view not in views(con):
            continue
        rep = quality_report(con, view, id_col).drop(["first_ts", "last_ts"])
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
