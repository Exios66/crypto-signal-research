"""Forward log returns of the last price.

On a regular 1-second grid, the label for row ``ts`` and horizon ``h`` is

    ret_h(ts) = log(last[ts + h]) - log(last[ts])

with both prices taken at the *end* of their bars, so the label's information
window is ``(ts + 1s, ts + (h + 1)s]``. :func:`label_end` gives its end, which the
purged cross-validation uses.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from csr.bars import assert_regular_grid

NS_PER_S = 1_000_000_000


def label_col(h: int) -> str:
    return f"ret_{h}s"


def forward_returns(bars: pl.DataFrame, horizons: list[int], price: str = "last") -> pl.DataFrame:
    """Add ``ret_<h>s`` columns. Rows within h seconds of the end get null."""
    assert_regular_grid(bars)
    logp = pl.col(price).log()
    return bars.with_columns([(logp.shift(-h) - logp).alias(label_col(h)) for h in horizons])


def label_end(ts_ns: np.ndarray, h: int) -> np.ndarray:
    """End of the label window (ns) for rows stamped ``ts_ns``: ts + (h + 1) seconds."""
    return np.asarray(ts_ns, dtype=np.int64) + (h + 1) * NS_PER_S
