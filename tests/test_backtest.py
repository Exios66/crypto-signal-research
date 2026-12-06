"""test_backtest: cash + position x price reconciles every step; zero signal costs exactly zero."""

import math

import numpy as np
import pytest

from csr.backtest import daily_returns, hold_signal, run_backtest


def test_hold_signal():
    pred = np.array([0.0, 2.0, 0.0, 0.0, -3.0, 0.5, np.nan, -2.0])
    t = hold_signal(pred, horizon=2, threshold=1.0)
    assert t.tolist() == [0, 1, 1, 0, -1, -1, 0, -1]


def _reconcile(price, res, cost_rate):
    cash, units = 0.0, 0.0
    for i, p in enumerate(price):
        du = res.units[i] - units
        cost = abs(du) * p * cost_rate
        cash -= du * p + cost
        units = res.units[i]
        assert math.isclose(res.cash[i], cash, abs_tol=1e-12)
        assert math.isclose(res.costs[i], cost, abs_tol=1e-15)
        assert math.isclose(res.equity[i], cash + units * p, abs_tol=1e-12)


@pytest.mark.parametrize("cost_rate", [0.0, 0.0006, 0.002])
def test_accounting_reconciles_every_step(cost_rate):
    rng = np.random.default_rng(7)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 500)))
    target = hold_signal(rng.normal(0, 1, 500), horizon=5, threshold=1.0)
    res = run_backtest(price, target, cost_rate)
    _reconcile(price, res, cost_rate)
    assert res.units[-1] == 0  # closed at the end, so equity is realized


def test_zero_signal_gives_exactly_zero():
    price = np.linspace(100, 120, 50)
    res = run_backtest(price, np.zeros(50), cost_rate=0.001)
    assert np.all(res.equity == 0.0) and res.total_costs == 0.0 and res.turnover == 0.0


def test_round_trip_hand_example():
    # buy 1 notional at 100 (0.01 units), sell at 110: gross +0.1; costs 0.1% of 1 + 0.1% of 1.1
    price = np.array([100.0, 105.0, 110.0])
    res = run_backtest(price, np.array([1, 1, 0]), cost_rate=0.001)
    assert math.isclose(res.equity[-1], 0.1 - 0.001 - 0.0011)
    assert math.isclose(run_backtest(price, np.array([1, 1, 0]), 0.0).equity[-1], 0.1)


def test_flip_sizes_new_position_at_flip_price():
    price = np.array([100.0, 200.0, 200.0])
    res = run_backtest(price, np.array([1, -1, 0]), cost_rate=0.0)
    assert res.units.tolist() == [0.01, -1 / 200, 0.0]


def test_nan_cost_rejected():
    with pytest.raises(ValueError):
        run_backtest(np.ones(3), np.zeros(3), float("nan"))


def test_daily_returns_sum_to_total():
    price = np.array([100.0, 101.0, 102.0, 101.0])
    res = run_backtest(price, np.array([1, 1, -1, 0]), 0.0)
    r = daily_returns(res, np.array([0, 0, 1, 1]))
    assert math.isclose(r.sum(), res.equity[-1])


def test_hold_signal_rejects_zero_horizon():
    with pytest.raises(ValueError):
        hold_signal(np.array([1.0, 2.0]), 0, 0.5)


def test_hold_signal_blocks_entries_where_not_allowed():
    pred = np.array([2.0, 2.0, 2.0, 0.0, 0.0])
    can = np.array([False, True, True, True, True])
    assert hold_signal(pred, 2, 1.0, can).tolist() == [0, 1, 1, 0, 0]
