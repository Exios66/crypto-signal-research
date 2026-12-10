"""Forward log returns of the last price.

On a regular 1-second grid, the label for row ``ts`` and horizon ``h`` is

    ret_h(ts) = log(last[ts + h]) - log(last[ts])

with both prices taken at the *end* of their bars, so the label's information
window is ``(ts + 1s, ts + (h + 1)s]``. :func:`label_end` gives its end, which the
purged cross-validation uses.

**Skip-one-bar labels** (bid-ask bounce robustness check): the last trade of bar
``ts`` prints at the bid or the ask, and the feature that saw it also predicts the
bounce back to mid. ``ret_<h>s_skip1(ts) = log(last[ts + 1 + h]) - log(last[ts + 1])``
starts one bar later, after the bounce, so a signal that only predicts the bounce
loses its IC on it.

If the bars carry a ``stale`` column (no trade for over 60 s, e.g. an exchange
outage), a label is null when any bar from its start to its end is stale: a
forward-filled price across an outage is not a tradable return.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from csr.bars import assert_regular_grid

NS_PER_S = 1_000_000_000


def label_col(h: int, skip: int = 0) -> str:
    return f"ret_{h}s" if skip == 0 else f"ret_{h}s_skip{skip}"


def forward_returns(bars: pl.DataFrame, horizons: list[int], price: str = "last",
                    skip: int = 0) -> pl.DataFrame:
    """Add ``ret_<h>s`` (or ``ret_<h>s_skip<k>``) columns. Rows near the end get null."""
    assert_regular_grid(bars)
    logp = pl.col(price).log()
    out = bars.with_columns(
        [(logp.shift(-(h + skip)) - logp.shift(-skip)).alias(label_col(h, skip)) for h in horizons])
    if "stale" not in bars.columns:
        return out
    # number of stale bars in [ts, ts + skip + h] = cs[ts + skip + h] - cs[ts] + stale[ts]
    stale = pl.col("stale").cast(pl.Int64)
    cs = stale.cum_sum()
    return out.with_columns([
        pl.when((cs.shift(-(h + skip)) - cs + stale) > 0).then(None)
        .otherwise(pl.col(label_col(h, skip))).alias(label_col(h, skip))
        for h in horizons
    ])


def label_end(ts_ns: np.ndarray, h: int, skip: int = 0) -> np.ndarray:
    """End of the label window (ns) for rows stamped ``ts_ns``: ts + (h + skip + 1) seconds."""
    return np.asarray(ts_ns, dtype=np.int64) + (h + skip + 1) * NS_PER_S
