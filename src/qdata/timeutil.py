"""Timestamp normalization.

Binance Vision spot files switched to **microseconds** from 2025-01-01; futures
files are **milliseconds**. Rather than keying on dates, infer the unit from the
magnitude of each value. Any epoch time between 1973 and 2286 is unambiguous:

    milliseconds  ~ 1.0e12 .. 1.0e13   (< 1e14)
    microseconds  ~ 1.0e15 .. 1.0e16   (< 1e17)
    nanoseconds   ~ 1.0e18 .. 1.0e19
"""

from __future__ import annotations

import numpy as np
import polars as pl

MS_MAX = 10**14
US_MAX = 10**17


def to_ns_expr(col: str | pl.Expr) -> pl.Expr:
    """Polars expression: integer epoch (ms, us or ns, per value) -> Datetime[ns, UTC]."""
    e = pl.col(col) if isinstance(col, str) else col
    e = e.cast(pl.Int64)
    ns = (
        pl.when(e < MS_MAX).then(e * 1_000_000)
        .when(e < US_MAX).then(e * 1_000)
        .otherwise(e)
    )
    return ns.cast(pl.Datetime("ns", "UTC"))


def to_ns_array(values: np.ndarray) -> np.ndarray:
    """NumPy version of :func:`to_ns_expr`, returning int64 nanoseconds since epoch."""
    v = np.asarray(values, dtype=np.int64)
    return np.where(v < MS_MAX, v * 1_000_000, np.where(v < US_MAX, v * 1_000, v))
