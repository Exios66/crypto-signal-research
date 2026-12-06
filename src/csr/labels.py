"""Forward log returns of the last price.

On a regular 1-second grid, the label for row ``ts`` and horizon ``h`` is

    ret_h(ts) = log(last[ts + h]) - log(last[ts])

with both prices taken at the *end* of their bars, so the label's information
window is ``(ts + 1s, ts + (h + 1)s]``. :func:`label_end` gives its end, which the
purged cross-validation uses.

If the bars carry a ``stale`` column (no trade for over 60 s, e.g. an exchange
outage), a label is null when bar ``ts`` or any bar in ``(ts, ts + h]`` is stale:
a forward-filled price across an outage is not a tradable return.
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
    out = bars.with_columns([(logp.shift(-h) - logp).alias(label_col(h)) for h in horizons])
    if "stale" not in bars.columns:
        return out
    cs = pl.col("stale").cast(pl.Int64).cum_sum()
    return out.with_columns([
        pl.when(pl.col("stale") | ((cs.shift(-h) - cs) > 0)).then(None)
        .otherwise(pl.col(label_col(h))).alias(label_col(h))
        for h in horizons
    ])


def label_end(ts_ns: np.ndarray, h: int) -> np.ndarray:
    """End of the label window (ns) for rows stamped ``ts_ns``: ts + (h + 1) seconds."""
    return np.asarray(ts_ns, dtype=np.int64) + (h + 1) * NS_PER_S
