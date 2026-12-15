import datetime as dt

import pytest

from qdata.paths import FileSpec, file_specs, month_range, partition_dir


def test_confirmed_monthly_kline_url():
    s = FileSpec("spot", "klines", "BTCUSDT", "2025-01", "monthly", "1h")
    assert s.url == ("https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/"
                     "BTCUSDT-1h-2025-01.zip")
    assert s.checksum_url == s.url + ".CHECKSUM"


def test_daily_futures_aggtrades_url():
    s = FileSpec("futures", "aggTrades", "ETHUSDT", "2026-11-01")
    assert s.url == ("https://data.binance.vision/data/futures/um/daily/aggTrades/ETHUSDT/"
                     "ETHUSDT-aggTrades-2026-11-01.zip")


def test_specs_inclusive_range():
    specs = file_specs("spot", "aggTrades", "btcusdt", dt.date(2026, 10, 30), dt.date(2026, 11, 2))
    assert [s.period for s in specs] == ["2026-10-30", "2026-10-31", "2026-11-01", "2026-11-02"]
    assert all(s.symbol == "BTCUSDT" for s in specs)


def test_month_range_crosses_year():
    assert list(month_range(dt.date(2025, 11, 5), dt.date(2026, 2, 1))) == [
        "2025-11", "2025-12", "2026-01", "2026-02"]


def test_klines_need_interval():
    with pytest.raises(ValueError):
        FileSpec("spot", "klines", "BTCUSDT", "2026-11-01")
    with pytest.raises(ValueError):
        FileSpec("spot", "aggTrades", "BTCUSDT", "2026-11-01", interval="1m")


def test_partition_dir(tmp_path):
    p = partition_dir("aggTrades", "spot", "BTCUSDT", dt.date(2026, 11, 1), tmp_path)
    assert p == tmp_path / "aggTrades" / "market=spot" / "symbol=BTCUSDT" / "date=2026-11-01"


def test_book_depth_is_futures_only():
    with pytest.raises(ValueError, match="futures only"):
        FileSpec("spot", "bookDepth", "BTCUSDT", "2026-11-01")
    assert FileSpec("futures", "bookDepth", "BTCUSDT", "2026-11-01").url.endswith(
        "/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2026-11-01.zip")
