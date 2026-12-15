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
    assert has_header(b"timestamp,percentage,depth,notional")
    assert not has_header(b"2026-10-20 00:00:01,-5.00,10053.985,808006890.8795")


def test_book_depth_rows():
    raw = (b"timestamp,percentage,depth,notional\n"
           b"2026-10-20 00:00:01,-0.20,812.5,66000000.0\n"
           b"2026-10-20 00:00:01,0.20,640.0,52000000.0\n"
           b"2026-10-20 00:00:01,0.20,640.0,52000000.0\n"
           b"2026-10-20 00:00:30,-0.20,800.0,65000000.0\n")
    df = read_csv_bytes(raw, "futures", "bookDepth")
    assert df.columns == ["ts", "percentage", "depth", "notional"]
    assert df.schema["ts"] == pl.Datetime("ns", "UTC")
    assert df["ts"][0] == dt.datetime(2026, 10, 20, 0, 0, 1, tzinfo=dt.UTC)
    assert df["percentage"].to_list() == [-0.2, 0.2, 0.2, -0.2]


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


def test_daily_zip_keeps_only_its_own_date(tmp_path):
    """A row stamped after midnight inside the 2026-11-01 zip must not create the
    2026-11-02 partition (which would then make the real 11-02 zip look converted)."""
    raw, out = tmp_path / "raw", tmp_path / "pq"
    next_day_us = (MOMENT_MS + 86_400_000) * 1000
    rows = SPOT_ROWS + f"102,2256.00,0.020,13,13,{next_day_us},True,True\n".encode()
    z = raw / "spot/daily/aggTrades/ETHUSDT/ETHUSDT-aggTrades-2026-11-01.zip"
    _write_zip(z, "ETHUSDT-aggTrades-2026-11-01.csv", rows)
    assert convert(raw=raw, out_root=out) == 1
    base = out / "aggTrades/market=spot/symbol=ETHUSDT"
    assert (base / "date=2026-11-01/part-0.parquet").exists()
    assert not (base / "date=2026-11-02").exists()


def test_book_depth_partition_drops_duplicate_snapshot_rows(tmp_path):
    from qdata.to_parquet import write_partitions

    raw = (b"timestamp,percentage,depth,notional\n"
           b"2026-10-20 00:00:01,-0.20,812.5,66000000.0\n"
           b"2026-10-20 00:00:01,0.20,640.0,52000000.0\n"
           b"2026-10-20 00:00:01,0.20,640.0,52000000.0\n")
    df = read_csv_bytes(raw, "futures", "bookDepth")
    out = write_partitions(df, "bookDepth", "futures", "BTCUSDT", tmp_path,
                           only_date=dt.date(2026, 10, 20))
    assert len(out) == 1 and pl.read_parquet(out[0]).height == 2
