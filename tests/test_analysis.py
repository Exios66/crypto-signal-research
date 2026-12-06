"""Complementary analyses: lead-lag detection and the break-even cost identity."""

import numpy as np
import polars as pl

from csr.analysis import break_even, lagged_corr


def test_lagged_corr_finds_a_known_lead():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5000)
    y = np.r_[np.zeros(2), x[:-2]] + 0.5 * rng.standard_normal(5000)  # y follows x by 2 bars
    lags = list(range(-4, 5))
    c = lagged_corr(x, y, lags)
    assert lags[int(np.nanargmax(c))] == 2
    assert c[lags.index(2)] > 0.8 and abs(c[lags.index(-2)]) < 0.05


def test_lagged_corr_ignores_nans_and_short_samples():
    x = np.array([np.nan] * 100)
    assert np.isnan(lagged_corr(x, x, [0, 1])).all()


def test_break_even_equals_cost_when_net_is_zero():
    # net = gross - cost_rate * turnover; choose gross so that the total net is exactly zero
    cost, turnover = 0.0005, np.array([1000.0, 2000.0, 500.0])
    gross = cost * turnover
    daily = pl.DataFrame({"segment": "dev", "symbol": "BTCUSDT", "market": "futures",
                          "horizon_s": 30, "quantile": 0.9, "gross": gross,
                          "turnover": turnover, "cost_rate": cost})
    be = break_even(daily).row(0, named=True)
    assert np.isclose(be["break_even_bps"], be["cost_bps"]) and np.isclose(be["cost_bps"], 5.0)
