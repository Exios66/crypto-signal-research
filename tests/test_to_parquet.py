"""Parsing Binance CSVs: header detection, timestamp units, side, dedup, partitions.

The rows below mimic the real file layouts (spot: no header, microsecond times,
8 columns with 'True'; futures: header row, millisecond times, 7 columns with
'false'), checked against 2026-11-01 files on 2026-12-06.
"""

import datetime as dt
import zipfile

import polars as pl

from qdata.to_parquet import convert, has_header, read_csv_bytes, read_zip

# 2026-11-01 00:00:00.500 UTC
MOMENT_MS = 1793491200500
SPOT_ROWS = (
    f"100,2255.65,0.003,10,10,{MOMENT_MS * 1000},True,True\n"
    f"101,2255.70,0.010,11,12,{MOMENT_MS * 1000 + 250_000},False,True\n"
    f"101,2255.70,0.010,11,12,{MOMENT_MS * 1000 + 250_000},False,True\n"  # duplicate id
).encode()
FUT_ROWS = (
    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
    f"500,2254.54,0.98,7,7,{MOMENT_MS},false\n"
    f"501,2254.53,0.114,8,9,{MOMENT_MS + 300},true\n"
).encode()


def test_header_detection():
    assert has_header(b"agg_trade_id,price,quantity")
    assert has_header(b"open_time,open,high")
    assert not has_header(b"1793491200000,77522.60,77522.70")
    assert not has_header(b"2111555433,2255.65,0.003")


def test_spot_and_futures_same_moment_within_one_second():
    spot = read_csv_bytes(SPOT_ROWS, "spot", "aggTrades")
    fut = read_csv_bytes(FUT_ROWS, "futures", "aggTrades")
    assert spot.schema["ts"] == pl.Datetime("ns", "UTC")
    assert fut.schema["ts"] == pl.Datetime("ns", "UTC")
    gap = abs(spot["ts"][0] - fut["ts"][0])
    assert gap < dt.timedelta(seconds=1)
    assert spot["ts"][0] == fut["ts"][0]  # same instant, different raw units
    assert spot["ts"][0] == dt.datetime(2026, 11, 1, 0, 0, 0, 500_000, tzinfo=dt.UTC)


def test_side_sign_buyer_is_maker_means_seller_aggressor():
    spot = read_csv_bytes(SPOT_ROWS, "spot", "aggTrades")
    fut = read_csv_bytes(FUT_ROWS, "futures", "aggTrades")
    assert spot["side"].to_list()[:2] == [-1, 1]   # True -> -1, False -> +1
    assert fut["side"].to_list() == [1, -1]        # false -> +1, true -> -1


def test_klines_with_and_without_header():
    row = ("1793491200000,77522.60,77522.70,77477.40,77477.50,49.403,1793491259999,"
           "3828567.8,1458,9.25,716903.28,0\n")
    hdr = ("open_time,open,high,low,close,volume,close_time,quote_volume,count,"
           "taker_buy_volume,taker_buy_quote_volume,ignore\n")
    a = read_csv_bytes((hdr + row).encode(), "futures", "klines")
    us_row = row.replace("1793491200000,", "1793491200000000,").replace(
        "1793491259999,", "1793491259999999,")
    b = read_csv_bytes(us_row.encode(), "spot", "klines")
    assert a.height == b.height == 1
    assert a["open_time"][0] == b["open_time"][0]
    assert "ignore" not in a.columns


def _write_zip(path, name, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(name, data)
    path.with_name(path.name + ".CHECKSUM").write_text("verified\n")


def test_convert_writes_deduplicated_partitions(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "pq"
    z = raw / "spot/daily/aggTrades/ETHUSDT/ETHUSDT-aggTrades-2026-11-01.zip"
    _write_zip(z, "ETHUSDT-aggTrades-2026-11-01.csv", SPOT_ROWS)
    assert read_zip(z, "spot", "aggTrades").height == 3
    assert convert(raw=raw, out_root=out) == 1
    f = out / "aggTrades/market=spot/symbol=ETHUSDT/date=2026-11-01/part-0.parquet"
    df = pl.read_parquet(f)
    assert df["agg_trade_id"].to_list() == [100, 101]
    # second run skips existing partitions
    assert convert(raw=raw, out_root=out) == 0


def test_unverified_zip_is_ignored(tmp_path):
    raw = tmp_path / "raw"
    z = raw / "spot/daily/aggTrades/ETHUSDT/ETHUSDT-aggTrades-2026-11-01.zip"
    _write_zip(z, "x.csv", SPOT_ROWS)
    z.with_name(z.name + ".CHECKSUM").unlink()
    assert convert(raw=raw, out_root=tmp_path / "pq") == 0


def test_stray_next_day_row_does_not_block_next_day(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "pq"
    next_day_us = (MOMENT_MS + 86_400_000) * 1000
    day1 = SPOT_ROWS + f"102,2256.0,0.01,13,13,{next_day_us},False,True\n".encode()
    day2 = f"200,2260.0,0.5,20,20,{next_day_us + 5_000_000},True,True\n".encode()
    base = raw / "spot/daily/aggTrades/ETHUSDT"
    _write_zip(base / "ETHUSDT-aggTrades-2026-11-01.zip", "a.csv", day1)
    _write_zip(base / "ETHUSDT-aggTrades-2026-11-02.zip", "b.csv", day2)
    assert convert(raw=raw, out_root=out) == 2
    d2 = pl.read_parquet(out / "aggTrades/market=spot/symbol=ETHUSDT/date=2026-11-02/part-0.parquet")
    assert d2["agg_trade_id"].to_list() == [200]


def test_convert_date_filter(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "pq"
    z = raw / "spot/daily/aggTrades/ETHUSDT/ETHUSDT-aggTrades-2026-11-01.zip"
    _write_zip(z, "a.csv", SPOT_ROWS)
    assert convert(raw=raw, out_root=out, dates=[dt.date(2026, 11, 2)]) == 0
    assert convert(raw=raw, out_root=out, dates=[dt.date(2026, 11, 1)]) == 1
