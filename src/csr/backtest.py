"""Cost-aware strategy P&L on the 1-second grid.

Rule: when |prediction| passes ``threshold`` and the book is flat, take the sign
of the prediction and hold it for ``horizon`` bars; then re-check. Trades fill at
the bar's last price (decision at the end of the bar). Each trade pays
``cost_rate`` x traded notional, where cost_rate = taker fee + half spread.

Accounting identity, checked at every step by the tests:

    equity_t = cash_t + units_t * price_t
    cash_t   = cash_{t-1} - (units_t - units_{t-1}) * price_t - cost_t
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BacktestResult:
    target: np.ndarray   # -1, 0, +1 per bar
    units: np.ndarray    # position in base units at the end of each bar
    cash: np.ndarray
    equity: np.ndarray
    costs: np.ndarray    # cost paid on each bar
    traded_notional: np.ndarray

    @property
    def pnl(self) -> np.ndarray:
        return np.diff(self.equity, prepend=0.0)

    @property
    def total_costs(self) -> float:
        return float(self.costs.sum())

    @property
    def turnover(self) -> float:
        """Traded notional per bar, in units of the position notional."""
        return float(self.traded_notional.sum() / max(len(self.units), 1))


def hold_signal(pred: np.ndarray, horizon: int, threshold: float,
                can_enter: np.ndarray | None = None) -> np.ndarray:
    """Target position in {-1, 0, +1}: enter on |pred| > threshold when flat, hold h bars.

    ``can_enter`` (bool per bar) blocks entries, e.g. on stale bars during an outage.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1 bar, got {horizon}")
    pred = np.asarray(pred, float)
    n = pred.size
    ok = np.ones(n, bool) if can_enter is None else np.asarray(can_enter, bool)
    with np.errstate(invalid="ignore"):
        candidates = np.flatnonzero(ok & np.isfinite(pred) & (np.abs(pred) > threshold) & (pred != 0))
    target = np.zeros(n, dtype=np.int8)
    i = 0
    while i < candidates.size:  # one iteration per trade, not per bar
        t = candidates[i]
        end = min(t + horizon, n)
        target[t:end] = 1 if pred[t] > 0 else -1
        i = np.searchsorted(candidates, end, side="left")
    return target


def run_backtest(price: np.ndarray, target: np.ndarray, cost_rate: float,
                 notional: float = 1.0, close_at_end: bool = True) -> BacktestResult:
    """Simulate a book that holds ``target * notional`` (sized at entry) in quote currency."""
    if not np.isfinite(cost_rate) or cost_rate < 0:
        raise ValueError(f"cost_rate must be finite and >= 0, got {cost_rate}")
    price = np.asarray(price, float)
    target = np.asarray(target, dtype=np.int8).copy()
    if price.shape != target.shape:
        raise ValueError("price and target must have the same shape")
    if close_at_end and target.size:
        target[-1] = 0
    prev = np.concatenate([[0], target[:-1]]).astype(np.int8)
    if np.any(~np.isfinite(price) & ((target != 0) | (prev != 0))):
        raise ValueError("non-finite price on a bar where the position is held or changed")

    # Units are sized when the target changes and held constant while it does not.
    n = target.size
    change = np.diff(target, prepend=np.int8(0)) != 0
    sized = np.full(n, np.nan)
    sized[change] = target[change] * notional / price[change]
    last_change = np.maximum.accumulate(np.where(change, np.arange(n), 0))
    units = np.where(target == 0, 0.0, sized[last_change])

    d_units = np.diff(units, prepend=0.0)
    safe_price = np.where(np.isfinite(price), price, 0.0)
    traded = np.abs(d_units) * safe_price
    costs = traded * cost_rate
    cash = -np.cumsum(d_units * safe_price + costs)
    equity = cash + units * safe_price
    return BacktestResult(target, units, cash, equity, costs, traded / notional)


def daily_returns(result: BacktestResult, day: np.ndarray, notional: float = 1.0) -> np.ndarray:
    """P&L per day divided by notional (the per-period series for Sharpe and DSR)."""
    day = np.asarray(day)
    pnl = result.pnl
    return np.array([pnl[day == d].sum() / notional for d in np.unique(day)])
