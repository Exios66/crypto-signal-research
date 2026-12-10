"""test_dsr: reproduces a hand-worked example.

N = 20 variants, variance of their Sharpes V = 0.0016 (sd 0.04), best per-period
SR = 0.10 over T = 365 days, skew -0.5, kurtosis 4.

  Phi^-1(1 - 1/20)        = Phi^-1(0.95)     = 1.644854
  Phi^-1(1 - 1/(20 e))    = Phi^-1(0.981606) = 2.088110
  SR_0 = 0.04 * (0.422784 * 1.644854 + 0.577216 * 2.088110)
       = 0.04 * (0.695422 + 1.205290) = 0.076028
  denominator = 1 - (-0.5)(0.1) + (4 - 1)/4 * 0.01 = 1.0575
  z = (0.1 - 0.076028) * sqrt(364) / sqrt(1.0575) = 0.444743
  DSR = Phi(0.444743) = 0.67175
"""

import math

import numpy as np
import pytest

from csr.dsr import deflated_sharpe, deflated_sharpe_from_returns, expected_max_sharpe


def test_hand_worked_example():
    assert expected_max_sharpe(0.0016, 20) == pytest.approx(0.076028, abs=1e-6)
    assert deflated_sharpe(0.10, 365, -0.5, 4.0, 20, 0.0016) == pytest.approx(0.67175, abs=1e-5)


def test_single_trial_has_no_deflation():
    assert expected_max_sharpe(0.01, 1) == 0.0


def test_more_trials_deflate_more():
    vals = [deflated_sharpe(0.1, 365, 0, 3, n, 0.0016) for n in (2, 10, 100, 1000)]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))


def test_from_returns_normal_case():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 2000)
    out = deflated_sharpe_from_returns(r, 1, 0.0)
    assert math.isclose(out["sr"], r.mean() / r.std(ddof=1))
    assert out["kurt"] == pytest.approx(3, abs=0.3)
    assert 0 < out["dsr"] < 1


def test_too_few_returns_give_nan_not_an_error():
    for r in ([], [np.nan, np.nan], [0.01], [0.01, 0.02]):
        assert math.isnan(deflated_sharpe_from_returns(np.array(r, float), 10, 0.01)["dsr"])
