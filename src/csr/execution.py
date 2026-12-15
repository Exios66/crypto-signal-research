"""Phase-2 execution simulator: one UTC day of one strategy variant (PREREGISTRATION_PHASE2.md §3).

A decision on bar ``t`` uses only values known at the end of bar ``t``: the prediction,
the last price, the stale flag, the quote proxies (:mod:`csr.quotes`) and the activity
filter. One position at a time, one unit of notional, closed by the end of the day.

Entry. When flat, a bar is a candidate if it is not stale, passes the activity filter,
and ``|prediction| > threshold``; side = sign of the prediction.

* ``taker``: fill at the bar's last price (the phase-1 rule).
* ``maker_entry`` / ``maker_both``: post a limit order at the bid proxy (long) or the ask
  proxy (short) at the end of bar ``t``. It fills at that price in the first of bars
  ``t+1 .. t+ttl`` in which the market trades through it (``min_sell < bid`` for a resting
  buy, ``max_buy > ask`` for a resting sell; ``<=`` / ``>=`` under the "touch" rule).
  Otherwise it is cancelled at no cost at the end of bar ``t+ttl``, which is also the
  next bar on which a new entry can be decided.

Exit, counted from the entry fill bar ``f``:

* ``fixed``: the exit is decided on bar ``e = f + horizon``.
* ``signal``: ``e`` = the first bar in ``[f + horizon, f + max_mult * horizon]`` on which
  ``side * prediction <= 0``, else ``f + max_mult * horizon``. A missing prediction does
  not end the hold.

The exit is a taker fill at ``last[e]`` (``taker``, ``maker_entry``), or, for
``maker_both``, a passive order at the opposite proxy posted at the end of bar ``e``,
filled under the same trade-through rule in bars ``e+1 .. e+ttl`` (never on the day's last
bar); unfilled, the position is closed with a taker fill at the last price of bar
``e+ttl``, or of the last bar if that comes first. Once flat, the
next entry can be decided on the bar the position closed.

End of day: every exit is moved to the last bar at the latest and filled there as a
taker. A passive entry order can only fill up to the second-to-last bar, so a position
is never opened and closed on the day's last bar.

Fills do not depend on fees, so one simulation is priced under any fee schedule
(:func:`price_day`). Maker fills pay the maker fee and no half spread; taker fills pay the
taker fee plus the half spread.

Taker variants are kept as a target-position path and priced by
:func:`csr.backtest.run_backtest`, the phase-1 accounting itself: with a fixed exit and
no filter they are the phase-1 strategy exactly (two same-side holds that meet are one
continuous position, as in phase 1). Passive variants are priced from their fills with
the same identity, ``equity = cash + units * price``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from csr.backtest import run_backtest

EXECUTIONS = ("taker", "maker_entry", "maker_both")
EXITS = ("fixed", "signal")
FILTERS = ("none", "calm")
FILL_RULES = ("trade_through", "touch")


@dataclass(frozen=True)
class Rule:
    execution: str
    exit: str
    filter: str
    horizon: int
    ttl: int = 10
    max_hold_mult: int = 5
    fill_rule: str = "trade_through"

    def __post_init__(self):
        if self.execution not in EXECUTIONS or self.exit not in EXITS \
                or self.filter not in FILTERS or self.fill_rule not in FILL_RULES:
            raise ValueError(f"unknown rule {self}")
        if self.horizon < 1 or self.ttl < 1 or self.max_hold_mult < 1:
            raise ValueError(f"horizon, ttl and max_hold_mult must be >= 1: {self}")


@dataclass(frozen=True)
class Fees:
    """One-way costs as fractions of traded notional."""
    maker: float
    taker: float
    half_spread: float

    @property
    def taker_cost(self) -> float:
        return self.taker + self.half_spread

    def scaled(self, k: float) -> Fees:
        return Fees(self.maker * k, self.taker * k, self.half_spread * k)


@dataclass
class DayBook:
    """Per-bar inputs for one day, all known at the end of their bar."""
    pred: np.ndarray
    last: np.ndarray
    stale: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    min_sell: np.ndarray
    max_buy: np.ndarray
    calm: np.ndarray   # True where the activity filter allows an entry

    def __post_init__(self):
        n = len(self.last)
        for name in ("pred", "stale", "bid", "ask", "min_sell", "max_buy", "calm"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} has {len(getattr(self, name))} bars, last has {n}")

    @property
    def n(self) -> int:
        return len(self.last)


@dataclass
class Fill:
    bar: int
    units: float     # signed change in position (base units)
    price: float
    maker: bool


@dataclass
class DayTrades:
    """What one variant did on one day; priced by :func:`price_day`."""
    n_trades: int
    target: np.ndarray | None = None          # taker variants: -1/0/+1 per bar
    fills: list[Fill] = field(default_factory=list)  # passive variants
    unfilled_entries: int = 0
    taker_exits: int = 0                       # maker_both: passive exits closed by a taker
                                               # fill (10-bar timeout or the end of the day)


def _candidates(book: DayBook, rule: Rule, threshold: float) -> np.ndarray:
    ok = ~np.asarray(book.stale, bool)
    if rule.filter == "calm":
        ok &= np.asarray(book.calm, bool)
    p = np.asarray(book.pred, float)
    with np.errstate(invalid="ignore"):
        return np.flatnonzero(ok & np.isfinite(p) & (np.abs(p) > threshold) & (p != 0))


def _exit_bar(book: DayBook, rule: Rule, f: int, side: int) -> int:
    """Bar on which the exit is decided, for an entry filled on bar ``f``."""
    last_bar = book.n - 1
    first = f + rule.horizon
    if rule.exit == "fixed" or first >= last_bar:
        return min(first, last_bar)
    cap = min(f + rule.max_hold_mult * rule.horizon, last_bar)
    with np.errstate(invalid="ignore"):
        hit = np.flatnonzero(side * np.asarray(book.pred[first:cap + 1], float) <= 0)
    return first + int(hit[0]) if hit.size else cap


def _passive_fill(book: DayBook, rule: Rule, buy: bool, price: float, start: int,
                  stop: int) -> int | None:
    """First bar in ``[start, stop]`` that trades through (or touches) a resting order."""
    if not np.isfinite(price) or start > stop:
        return None
    with np.errstate(invalid="ignore"):
        if buy:   # resting bid: reached by a seller-initiated trade at or below it
            seg = np.asarray(book.min_sell[start:stop + 1], float)
            hit = seg < price if rule.fill_rule == "trade_through" else seg <= price
        else:     # resting ask: reached by a buyer-initiated trade at or above it
            seg = np.asarray(book.max_buy[start:stop + 1], float)
            hit = seg > price if rule.fill_rule == "trade_through" else seg >= price
    idx = np.flatnonzero(hit)
    return start + int(idx[0]) if idx.size else None


def _simulate_taker(book: DayBook, rule: Rule, threshold: float) -> DayTrades:
    """Target path. With a fixed exit this is :func:`csr.backtest.hold_signal` exactly."""
    cand = _candidates(book, rule, threshold)
    n = book.n
    target = np.zeros(n, dtype=np.int8)
    i = 0
    while i < cand.size:
        f = int(cand[i])
        side = 1 if book.pred[f] > 0 else -1
        e = _exit_bar(book, rule, f, side) if rule.exit == "signal" else min(f + rule.horizon, n)
        target[f:e] = side
        # A signal-exit candidate on the last bar has e == f (no hold possible): step past it.
        # A fixed exit always has e > f, so this changes nothing on the phase-1 path.
        i = int(np.searchsorted(cand, max(e, f + 1), side="left"))
    # Counted on the path before the end-of-day close, exactly as phase 1 counts them (an
    # entry signal on the day's last bar counts once although run_backtest never trades it).
    entries = int(np.sum((target != 0) & (np.diff(target, prepend=np.int8(0)) != 0)))
    return DayTrades(n_trades=entries, target=target)


def _simulate_passive(book: DayBook, rule: Rule, threshold: float) -> DayTrades:
    cand = _candidates(book, rule, threshold)
    n, last_bar = book.n, book.n - 1
    out = DayTrades(n_trades=0)
    i = 0
    while i < cand.size:
        t = int(cand[i])
        side = 1 if book.pred[t] > 0 else -1
        px = float(book.bid[t] if side > 0 else book.ask[t])
        f = _passive_fill(book, rule, side > 0, px, t + 1, min(t + rule.ttl, n - 2))
        if f is None:
            out.unfilled_entries += 1
            i = int(np.searchsorted(cand, t + rule.ttl, side="left"))
            continue
        units = side / px
        out.fills.append(Fill(f, units, px, maker=True))
        out.n_trades += 1
        e = _exit_bar(book, rule, f, side)
        x = None
        if rule.execution == "maker_both" and e < last_bar:
            opp = float(book.ask[e] if side > 0 else book.bid[e])
            # the last bar is the end-of-day close, always a taker fill (§8.3)
            x = _passive_fill(book, rule, side < 0, opp, e + 1, min(e + rule.ttl, last_bar - 1))
            if x is not None:
                out.fills.append(Fill(x, -units, opp, maker=True))
            else:
                if np.isfinite(opp):
                    out.taker_exits += 1
                x = min(e + rule.ttl, last_bar) if np.isfinite(opp) else e
                out.fills.append(Fill(x, -units, float(book.last[x]), maker=False))
        else:
            x = e
            if rule.execution == "maker_both":   # exit decided on the last bar: end-of-day close
                out.taker_exits += 1
            out.fills.append(Fill(x, -units, float(book.last[x]), maker=False))
        i = int(np.searchsorted(cand, x, side="left"))
    return out


def simulate_day(book: DayBook, rule: Rule, threshold: float) -> DayTrades:
    """Trades of one variant on one day (fee-independent)."""
    if book.n == 0 or not np.isfinite(threshold):
        return DayTrades(n_trades=0, target=np.zeros(book.n, np.int8))
    if rule.execution == "taker":
        return _simulate_taker(book, rule, threshold)
    return _simulate_passive(book, rule, threshold)


def price_day(day: DayTrades, last: np.ndarray, fees: Fees | None) -> dict[str, float]:
    """P&L per unit notional (``fees=None`` for gross) and the maker / taker notional traded."""
    if day.target is not None:
        cost = 0.0 if fees is None else fees.taker_cost
        bt = run_backtest(last, day.target, cost)
        traded = float(bt.traded_notional.sum())
        return {"pnl": float(bt.equity[-1]) if bt.equity.size else 0.0,
                "maker_notional": 0.0, "taker_notional": traded}
    cash, mn, tn = 0.0, 0.0, 0.0
    for fl in day.fills:
        notional = abs(fl.units) * fl.price
        rate = 0.0 if fees is None else (fees.maker if fl.maker else fees.taker_cost)
        cash -= fl.units * fl.price + notional * rate
        if fl.maker:
            mn += notional
        else:
            tn += notional
    return {"pnl": cash, "maker_notional": mn, "taker_notional": tn}
