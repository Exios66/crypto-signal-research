"""Prediction metrics: daily Spearman IC, block-bootstrap intervals, hit rate, Newey-West t."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import rankdata


def spearman_ic(pred: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation over rows where both are finite (average ranks for ties)."""
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    ok = np.isfinite(pred) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    a, b = rankdata(pred[ok]), rankdata(y[ok])
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def daily_ic(pred: np.ndarray, y: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spearman IC per day. Returns (unique days, IC per day)."""
    day = np.asarray(day)
    days = np.unique(day)
    return days, np.array([spearman_ic(pred[day == d], y[day == d]) for d in days])


def hit_rate(pred: np.ndarray, y: np.ndarray) -> float:
    """Share of rows where sign(pred) == sign(y), among rows where both are non-zero."""
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    ok = np.isfinite(pred) & np.isfinite(y) & (pred != 0) & (y != 0)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.sign(pred[ok]) == np.sign(y[ok])))


def block_bootstrap_ci(
    x: np.ndarray,
    stat: Callable[[np.ndarray], float] = np.mean,
    reps: int = 10_000,
    block: int = 1,
    alpha: float = 0.05,
    seed: int | None = None,
) -> tuple[float, float]:
    """Percentile interval from a moving-block bootstrap of a (daily) series."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return (float("nan"), float("nan"))
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    stats = np.array([stat(x[i]) for i in idx])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def newey_west_se(x: np.ndarray, lags: int) -> float:
    """HAC (Bartlett kernel) standard error of the sample mean."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1.0 - k / (lags + 1)
        s += 2.0 * w * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(s / n))


def newey_west_tstat(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    se = newey_west_se(x, lags)
    return float(x.mean() / se) if se > 0 else float("nan")


def summarize_ic(pred: np.ndarray, y: np.ndarray, day: np.ndarray, *, reps: int = 10_000,
                 block: int = 1, nw_lags: int = 5, seed: int | None = None) -> dict[str, float]:
    days, ic = daily_ic(pred, y, day)
    lo, hi = block_bootstrap_ci(ic, reps=reps, block=block, seed=seed)
    return {
        "n_days": int(np.isfinite(ic).sum()),
        "mean_ic": float(np.nanmean(ic)) if np.isfinite(ic).any() else float("nan"),
        "ic_lo": lo,
        "ic_hi": hi,
        "ic_t_nw": newey_west_tstat(ic, nw_lags),
        "hit_rate": hit_rate(pred, y),
    }
