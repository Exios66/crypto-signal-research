import datetime as dt

import polars as pl

from qdata.catalog import connect, flag_issues, quality_report, write_report
from qdata.paths import partition_dir


def _write(root, market, symbol, date, ids, secs, prices):
    base = dt.datetime.combine(date, dt.time(), dt.UTC)
    df = pl.DataFrame({
        "agg_trade_id": ids,
        "ts": [base + dt.timedelta(seconds=s) for s in secs],
        "price": prices,
        "quantity": [1.0] * len(ids),
        "side": [1] * len(ids),
    }).with_columns(pl.col("ts").cast(pl.Datetime("ns", "UTC")))
    d = partition_dir("aggTrades", market, symbol, date, root)
    d.mkdir(parents=True)
    df.write_parquet(d / "part-0.parquet")


def test_quality_report_flags(tmp_path):
    d1, d2 = dt.date(2026, 11, 1), dt.date(2026, 11, 2)
    # day 1: clean; day 2: a 120 s gap, a duplicate id and a 10% jump
    _write(tmp_path, "spot", "BTCUSDT", d1, [1, 2, 3], [0, 10, 20], [100.0, 100.1, 100.2])
    _write(tmp_path, "spot", "BTCUSDT", d2, [4, 5, 5, 6], [0, 120, 121, 125],
           [100.0, 100.0, 100.0, 110.0])
    con = connect(tmp_path)
    rep = quality_report(con).sort("date")
    assert rep["rows"].to_list() == [3, 4]
    assert rep["duplicate_ids"].to_list() == [0, 1]
    assert rep["jumps_gt_5pct"].to_list() == [0, 1]
    # the gap from day 1's last trade (00:00:20) to day 2's first is >60 s and counts on day 2
    assert rep["gaps_gt_60s"].to_list() == [0, 2]
    assert flag_issues(rep)["date"].to_list() == [d2]

    out = tmp_path / "dq.md"
    write_report(con, out)
    assert "Binance Vision" in out.read_text()


def test_paths_with_quotes_are_escaped(tmp_path):
    root = tmp_path / "it's \"here\""
    _write(root, "spot", "BTCUSDT", dt.date(2026, 11, 1), [1, 2], [0, 1], [100.0, 100.0])
    rep = quality_report(connect(root))
    assert rep["rows"].to_list() == [2]


def test_report_can_be_restricted_to_days(tmp_path):
    d1, d2 = dt.date(2026, 11, 1), dt.date(2026, 11, 2)
    _write(tmp_path, "spot", "BTCUSDT", d1, [1], [0], [100.0])
    _write(tmp_path, "spot", "BTCUSDT", d2, [2], [0], [100.0])
    assert quality_report(connect(tmp_path), days={d1})["date"].to_list() == [d1]
