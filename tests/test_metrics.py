"""test_metrics: IC and hit rate match hand-computed values on a toy series."""

import math

import numpy as np
import pytest
from statsmodels.regression.linear_model import OLS

from csr.metrics import (
    block_bootstrap_ci,
    daily_ic,
    hit_rate,
    newey_west_se,
    newey_west_tstat,
    spearman_ic,
)


def test_spearman_hand_example():
    # ranks of pred: 1 2 3 4 5; ranks of y: 2 1 4 3 5 -> d = -1 1 -1 1 0, sum d^2 = 4
    pred = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    y = np.array([0.02, 0.01, 0.04, 0.03, 0.05])
    assert math.isclose(spearman_ic(pred, y), 1 - 6 * 4 / (5 * (25 - 1)))   # 0.8


def test_spearman_ignores_nan_and_handles_degenerate():
    assert math.isclose(spearman_ic([1, 2, np.nan, 3], [1, 2, 5, 3]), 1.0)
    assert math.isnan(spearman_ic([1, 1, 1], [1, 2, 3]))
    assert math.isnan(spearman_ic([1, 2], [1, 2]))


def test_daily_ic():
    day = np.array([0, 0, 0, 1, 1, 1])
    pred = np.array([1, 2, 3, 1, 2, 3.0])
    y = np.array([1, 2, 3, 3, 2, 1.0])
    days, ic = daily_ic(pred, y, day)
    assert days.tolist() == [0, 1] and ic.tolist() == [1.0, -1.0]


def test_hit_rate_hand_example():
    pred = np.array([1.0, -1.0, 2.0, 0.0, -0.5, 3.0])
    y = np.array([0.5, 0.2, -1.0, 1.0, -0.1, 0.0])
    # usable rows: 0 (hit), 1 (miss), 2 (miss), 4 (hit); row 3 pred=0, row 5 y=0
    assert hit_rate(pred, y) == 0.5


def test_newey_west_matches_statsmodels():
    rng = np.random.default_rng(3)
    x = rng.normal(0.1, 1, 200)
    x = x + 0.5 * np.roll(x, 1)
    fit = OLS(x, np.ones_like(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
    assert math.isclose(newey_west_se(x, 4), fit.bse[0], rel_tol=1e-10)
    assert math.isclose(newey_west_tstat(x, 4), fit.tvalues[0], rel_tol=1e-10)


def test_newey_west_zero_lags_is_plain_se():
    x = np.array([1.0, 2.0, 4.0, 7.0])
    assert math.isclose(newey_west_se(x, 0), x.std(ddof=0) / math.sqrt(4))


def test_bootstrap_interval_covers_mean_and_is_reproducible():
    rng = np.random.default_rng(0)
    x = rng.normal(0.02, 0.05, 40)
    lo, hi = block_bootstrap_ci(x, reps=4000, seed=1)
    assert lo < x.mean() < hi
    assert (lo, hi) == block_bootstrap_ci(x, reps=4000, seed=1)
    lo2, hi2 = block_bootstrap_ci(x, reps=4000, block=5, seed=1)
    assert lo2 < x.mean() < hi2


@pytest.mark.parametrize("block", [1, 3])
def test_bootstrap_constant_series(block):
    assert block_bootstrap_ci(np.full(10, 0.3), reps=100, block=block, seed=0) == pytest.approx((0.3, 0.3))
