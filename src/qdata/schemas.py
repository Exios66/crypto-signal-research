"""Column layouts of Binance Vision CSVs and the normalized Parquet schemas.

Raw files are read by position, never by header name: spot files have no header
row while futures files do (checked 2026-11-01 files), and header spellings differ
from the documentation. Header rows are detected, not assumed.
"""

from __future__ import annotations

# Raw CSV column names by (market, dataset), in file order.
RAW_COLUMNS: dict[tuple[str, str], list[str]] = {
    ("spot", "aggTrades"): [
        "agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
        "timestamp", "is_buyer_maker", "is_best_match",
    ],
    ("futures", "aggTrades"): [
        "agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
        "timestamp", "is_buyer_maker",
    ],
    ("spot", "trades"): [
        "trade_id", "price", "quantity", "quote_quantity", "timestamp",
        "is_buyer_maker", "is_best_match",
    ],
    ("futures", "trades"): [
        "trade_id", "price", "quantity", "quote_quantity", "timestamp", "is_buyer_maker",
    ],
    ("spot", "klines"): [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ],
}
RAW_COLUMNS[("futures", "klines")] = RAW_COLUMNS[("spot", "klines")]
# Book depth snapshots (USD-M futures, about every 30 s): cumulative depth (base units) and
# notional (USDT) within +-percentage of the price; negative percentages are the bid side.
RAW_COLUMNS[("futures", "bookDepth")] = ["snapshot_time", "percentage", "depth", "notional"]

INT_COLS = {"agg_trade_id", "first_trade_id", "last_trade_id", "trade_id", "count"}
TIME_COLS = {"timestamp", "open_time", "close_time"}
DATETIME_STR_COLS = {"snapshot_time"}   # "YYYY-MM-DD HH:MM:SS", UTC
BOOL_COLS = {"is_buyer_maker", "is_best_match"}
FLOAT_COLS = {
    "price", "quantity", "quote_quantity", "open", "high", "low", "close", "volume",
    "quote_volume", "taker_buy_volume", "taker_buy_quote_volume", "percentage", "depth", "notional",
}
DROP_COLS = {"ignore"}

# Name of the per-row time column used for date partitioning, per dataset.
TS_COL = {"aggTrades": "ts", "trades": "ts", "klines": "open_time", "bookDepth": "ts"}
# Unique key used for de-duplication (a column, or several).
ID_COL: dict[str, str | list[str]] = {"aggTrades": "agg_trade_id", "trades": "trade_id",
                                      "klines": "open_time", "bookDepth": ["ts", "percentage"]}
