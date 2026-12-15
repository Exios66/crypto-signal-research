"""Phase-2 execution simulator: phase-1 equivalence, fill rules, exits, filter, day end,
fee linearity and no look-ahead. Synthetic arrays only."""

import numpy as np
import pytest

from csr import strategy
from csr.backtest import run_backtest
from csr.execution import DayBook, Fees, Fill, Rule, price_day, simulate_day

FEES = Fees(maker=0.0002, taker=0.0005, half_spread=0.000001)
NAN = np.nan


def random_book(n=3000, seed=0, stale_runs=True) -> DayBook:
    rng = np.random.default_rng(seed)
    last = 100 * np.exp(np.cumsum(rng.normal(0, 2e-4, n)))
    tick = 0.01
    bid, ask = last - tick * rng.integers(0, 3, n), last + tick * rng.integers(0, 3, n)
    min_sell = np.where(rng.random(n) < 0.7, bid - tick * rng.integers(0, 4, n), NAN)
    max_buy = np.where(rng.random(n) < 0.7, ask + tick * rng.integers(0, 4, n), NAN)
    pred = rng.normal(0, 1, n)
    pred[rng.random(n) < 0.05] = NAN
    stale = np.zeros(n, bool)
    if stale_runs:
        stale[500:560] = True
    calm = rng.random(n) < 0.6
    return DayBook(pred, last, stale, bid, ask, min_sell, max_buy, calm)


def book_from(n, **kw) -> DayBook:
    """A flat 100.0 market with no trades through anything unless given."""
    base = {"pred": np.zeros(n), "last": np.full(n, 100.0), "stale": np.zeros(n, bool),
            "bid": np.full(n, 99.99), "ask": np.full(n, 100.01), "min_sell": np.full(n, NAN),
            "max_buy": np.full(n, NAN), "calm": np.ones(n, bool)}
    base.update({k: np.asarray(v, float) if k not in ("stale", "calm") else np.asarray(v, bool)
                 for k, v in kw.items()})
    return DayBook(**base)


# ---------------------------------------------------------------- phase-1 equivalence

@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("h", [1, 7, 60])
@pytest.mark.parametrize("q", [0.5, 0.9, 0.99])
def test_taker_fixed_none_is_phase1_exactly(seed, h, q):
    b = random_book(seed=seed)
    thr = float(np.nanquantile(np.abs(b.pred), q))
    cost = FEES.taker_cost
    want = strategy.simulate_day(b.pred, b.last, b.stale, h, thr, cost)
    day = simulate_day(b, Rule("taker", "fixed", "none", h), thr)
    gross, net = price_day(day, b.last, None), price_day(day, b.last, FEES)
    net2 = price_day(day, b.last, FEES.scaled(2))
    assert gross["pnl"] == want["gross"]          # bit for bit, not approximately
    assert net["pnl"] == want["net"]
    assert net2["pnl"] == want["net_2x"]
    assert day.n_trades == want["n_trades"]
    assert gross["taker_notional"] == want["turnover"]
    assert gross["maker_notional"] == 0.0


# ---------------------------------------------------------------- passive fills

def test_maker_entry_fills_only_when_traded_through():
    n = 40
    pred = np.zeros(n)
    pred[2] = 1.0                       # long signal at bar 2: buy order at bid 99.99
    min_sell = np.full(n, NAN)
    min_sell[4] = 99.99                 # touches, does not trade through
    min_sell[6] = 99.98                 # trades through -> fill on bar 6
    b = book_from(n, pred=pred, min_sell=min_sell)
    day = simulate_day(b, Rule("maker_entry", "fixed", "none", 5), 0.5)
    assert day.fills[0] == Fill(6, 1 / 99.99, 99.99, True)
    assert day.fills[1].bar == 11 and not day.fills[1].maker and day.fills[1].price == 100.0
    touch = simulate_day(b, Rule("maker_entry", "fixed", "none", 5, fill_rule="touch"), 0.5)
    assert touch.fills[0].bar == 4


def test_maker_entry_cancelled_after_ttl_at_no_cost():
    n = 40
    pred = np.zeros(n)
    pred[2] = -1.0                     # short at the ask 100.01
    max_buy = np.full(n, NAN)
    max_buy[13] = 100.02               # bar 13 = t + 11: one bar too late
    b = book_from(n, pred=pred, max_buy=max_buy)
    day = simulate_day(b, Rule("maker_entry", "fixed", "none", 5, ttl=10), 0.5)
    assert day.fills == [] and day.n_trades == 0 and day.unfilled_entries == 1
    assert price_day(day, b.last, FEES)["pnl"] == 0.0
    max_buy[12] = 100.02               # t + 10: still in time
    day = simulate_day(book_from(n, pred=pred, max_buy=max_buy),
                       Rule("maker_entry", "fixed", "none", 5, ttl=10), 0.5)
    assert day.fills[0].bar == 12 and day.fills[0].units == -1 / 100.01


def test_new_entry_only_after_the_cancelled_order_expires():
    n = 60
    pred = np.zeros(n)
    pred[[2, 5, 12]] = 1.0             # bar 5 is inside the first order's life
    min_sell = np.full(n, NAN)
    min_sell[14] = 99.0
    b = book_from(n, pred=pred, min_sell=min_sell)
    day = simulate_day(b, Rule("maker_entry", "fixed", "none", 3, ttl=10), 0.5)
    assert day.unfilled_entries == 1   # bar 2 order expires at bar 12 ...
    assert [f.bar for f in day.fills] == [14, 17]   # ... and bar 12 posts the one that fills


def test_maker_both_passive_exit_and_taker_fallback():
    n = 60
    pred = np.zeros(n)
    pred[2] = 1.0
    min_sell, max_buy = np.full(n, NAN), np.full(n, NAN)
    min_sell[3] = 99.9                 # entry fill on bar 3 at 99.99
    max_buy[10] = 100.05               # exit decided on bar 8 (3 + 5); sell at 100.01 fills on 10
    b = book_from(n, pred=pred, min_sell=min_sell, max_buy=max_buy)
    day = simulate_day(b, Rule("maker_both", "fixed", "none", 5), 0.5)
    assert [(f.bar, f.price, f.maker) for f in day.fills] == [(3, 99.99, True), (10, 100.01, True)]
    p = price_day(day, b.last, FEES)
    u = 1 / 99.99
    assert p["pnl"] == pytest.approx(u * (100.01 - 99.99) - FEES.maker * u * (99.99 + 100.01))
    assert p["taker_notional"] == 0.0

    max_buy[10] = NAN                  # nobody lifts the ask: taker exit at bar 8 + 10
    last = np.full(n, 100.0)
    last[18] = 100.5
    day = simulate_day(book_from(n, pred=pred, min_sell=min_sell, max_buy=max_buy, last=last),
                       Rule("maker_both", "fixed", "none", 5), 0.5)
    assert (day.fills[1].bar, day.fills[1].price, day.fills[1].maker) == (18, 100.5, False)
    assert day.taker_exits == 1


# ---------------------------------------------------------------- exits and filter

def test_signal_exit_holds_at_least_h_and_at_most_max_mult_h():
    n = 200
    pred = np.full(n, 0.1)
    pred[10] = 1.0                     # entry (threshold 0.5) at bar 10, long
    pred[12] = -0.2                    # flips before h: ignored
    pred[17] = NAN                     # missing: does not end the hold
    pred[23] = -0.1                    # first flip at or after bar 10 + 5 -> exit on 23
    b = book_from(n, pred=pred)
    day = simulate_day(b, Rule("taker", "signal", "none", 5), 0.5)
    assert np.flatnonzero(day.target).tolist() == list(range(10, 23))
    pred[23] = 0.1                     # no flip: exit at 10 + 5 x 5
    day = simulate_day(book_from(n, pred=pred), Rule("taker", "signal", "none", 5), 0.5)
    assert np.flatnonzero(day.target).tolist() == list(range(10, 35))


def test_calm_filter_blocks_entries_and_none_ignores_it():
    b = random_book(seed=3)
    b.calm[:] = False
    assert simulate_day(b, Rule("taker", "fixed", "calm", 5), 0.5).n_trades == 0
    assert simulate_day(b, Rule("taker", "fixed", "none", 5), 0.5).n_trades > 0
    assert simulate_day(b, Rule("maker_entry", "fixed", "calm", 5), 0.5).fills == []


@pytest.mark.parametrize("execution", ["taker", "maker_entry", "maker_both"])
@pytest.mark.parametrize("exit_", ["fixed", "signal"])
def test_flat_at_day_end_and_no_stale_entries(execution, exit_):
    b = random_book(seed=5)
    day = simulate_day(b, Rule(execution, exit_, "none", 60), 1.0)
    assert day.n_trades > 0
    if day.target is not None:
        assert run_backtest(b.last, day.target, 0.0).units[-1] == 0.0
        entries = np.flatnonzero((day.target != 0) & (np.diff(day.target, prepend=0) != 0))
        assert not b.stale[entries].any()         # taker: filled on the signal bar
    else:   # passive: the signal bar precedes the fill; see the test below
        assert sum(f.units for f in day.fills) == pytest.approx(0.0, abs=1e-15)
        assert all(f.bar <= b.n - 1 for f in day.fills)
        assert all(f.bar <= b.n - 2 for f in day.fills[::2])        # entries


@pytest.mark.parametrize("execution", ["taker", "maker_entry", "maker_both"])
@pytest.mark.parametrize("exit_", ["fixed", "signal"])
def test_stale_signal_bar_opens_nothing(execution, exit_):
    n = 40
    pred = np.zeros(n)
    pred[5] = 1.0                      # the only signal
    min_sell = np.full(n, NAN)
    min_sell[6] = 99.0                 # a resting bid would fill on the next bar
    fresh = book_from(n, pred=pred, min_sell=min_sell)
    stale = np.zeros(n, bool)
    stale[5] = True
    rule = Rule(execution, exit_, "none", 5)
    assert simulate_day(fresh, rule, 0.5).n_trades > 0
    assert simulate_day(book_from(n, pred=pred, min_sell=min_sell, stale=stale), rule, 0.5).n_trades == 0


def test_passive_order_cannot_open_on_last_bar():
    n = 20
    pred = np.zeros(n)
    pred[17] = 1.0
    min_sell = np.full(n, NAN)
    min_sell[19] = 99.0                # only the last bar trades through
    b = book_from(n, pred=pred, min_sell=min_sell)
    assert simulate_day(b, Rule("maker_entry", "fixed", "none", 1), 0.5).fills == []


# ---------------------------------------------------------------- pricing and causality

@pytest.mark.parametrize("execution", ["taker", "maker_entry", "maker_both"])
def test_net_is_gross_minus_fees_on_notional(execution):
    b = random_book(seed=7)
    day = simulate_day(b, Rule(execution, "signal", "none", 30), 1.5)
    g, nt = price_day(day, b.last, None), price_day(day, b.last, FEES)
    assert day.n_trades > 0
    assert nt["pnl"] == pytest.approx(
        g["pnl"] - FEES.maker * g["maker_notional"] - FEES.taker_cost * g["taker_notional"],
        abs=1e-14)
    assert nt["maker_notional"] == g["maker_notional"]


@pytest.mark.parametrize("execution", ["taker", "maker_entry", "maker_both"])
def test_no_look_ahead(execution):
    """Scrambling every input after bar k leaves all trading before bar k unchanged."""
    b = random_book(seed=11)
    k = 1700
    rng = np.random.default_rng(1)
    c = DayBook(*[np.concatenate([a[:k], rng.permutation(a[k:])]) for a in (
        b.pred, b.last, b.stale, b.bid, b.ask, b.min_sell, b.max_buy, b.calm)])
    rule = Rule(execution, "signal", "calm", 20)
    d1, d2 = simulate_day(b, rule, 1.0), simulate_day(c, rule, 1.0)
    if execution == "taker":
        assert np.array_equal(d1.target[:k], d2.target[:k])
    else:
        assert [f for f in d1.fills if f.bar < k] == [f for f in d2.fills if f.bar < k]
        assert len(d1.fills) > 4


def test_maker_both_exit_on_the_last_bar_is_a_taker_close():
    n = 30
    pred = np.zeros(n)
    pred[10] = 1.0
    min_sell, max_buy = np.full(n, NAN), np.full(n, NAN)
    min_sell[11] = 99.0                # entry fill on bar 11; exit decided on 23
    max_buy[29] = 101.0                # only the last bar would take the passive exit
    b = book_from(n, pred=pred, min_sell=min_sell, max_buy=max_buy)
    day = simulate_day(b, Rule("maker_both", "fixed", "none", 12), 0.5)
    assert [(f.bar, f.maker) for f in day.fills] == [(11, True), (29, False)]


def test_signal_exit_candidate_on_the_last_bar_terminates():
    """It used to loop forever: e == f on the last bar never advanced the candidate index."""
    import signal

    def boom(*_):
        raise TimeoutError("simulate_day did not terminate")
    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(10)
    try:
        day = simulate_day(book_from(2, pred=[0.0, 1.0]), Rule("taker", "signal", "none", 1), 0.5)
        assert day.n_trades == 0 and not day.target.any()
        b = random_book(seed=5)
        b.pred[-1] = 5.0
        for ex in ("taker", "maker_entry", "maker_both"):
            simulate_day(b, Rule(ex, "signal", "none", 7), 0.5)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def test_maker_both_end_of_day_close_counts_as_a_taker_exit():
    n = 20
    pred = np.zeros(n)
    pred[16] = 1.0
    min_sell = np.full(n, NAN)
    min_sell[17] = 99.0                # entry fills on bar 17; exit at 22 is clipped to bar 19
    b = book_from(n, pred=pred, min_sell=min_sell)
    both = simulate_day(b, Rule("maker_both", "fixed", "none", 5), 0.5)
    assert [(f.bar, f.maker) for f in both.fills] == [(17, True), (19, False)]
    assert both.taker_exits == 1
    assert simulate_day(b, Rule("maker_entry", "fixed", "none", 5), 0.5).taker_exits == 0
