"""Data layer for Binance Vision public data: verified downloads, Parquet, DuckDB catalog.

Independent of the study code, so other projects can reuse it. Raw zips and
Parquet copies live under the data root (default ``~/quant-data``, override with
``QDATA_ROOT``) and never in git: the Binance Vision licence (CC BY-NC-SA 4.0)
does not allow re-hosting them.
"""

__version__ = "1.0.0"
