"""Deflated Sharpe ratio (Bailey and López de Prado, 2014).

With per-period Sharpe SR, T observations, skewness g3, (raw, non-excess) kurtosis
g4, N variants tried whose Sharpes have variance V, and Euler's constant gamma:

    SR_0 = sqrt(V) * [ (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)) ]
    DSR  = Phi( (SR - SR_0) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2) )

DSR is the probability that the true Sharpe exceeds SR_0, the Sharpe one would
expect from the best of N unskilled variants.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(var_sharpes: float, n_trials: int) -> float:
    """SR_0: expected maximum Sharpe of N independent zero-skill variants."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    g = EULER_GAMMA
    return math.sqrt(var_sharpes) * (
        (1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * math.e))
    )


def probabilistic_sharpe(sr: float, sr0: float, t_obs: int, skewness: float,
                         kurt: float) -> float:
    """PSR: P(true SR > sr0) given the estimate's non-normality. ``kurt`` is raw kurtosis.

    NaN when undefined: fewer than 2 observations, any NaN input, or a non-positive
    variance term.
    """
    if t_obs < 2 or not all(math.isfinite(x) for x in (sr, sr0, skewness, kurt)):
        return float("nan")
    den = 1 - skewness * sr + (kurt - 1) / 4 * sr**2
    if den <= 0:
        return float("nan")
    return float(norm.cdf((sr - sr0) * math.sqrt(t_obs - 1) / math.sqrt(den)))


def deflated_sharpe(sr: float, t_obs: int, skewness: float, kurt: float,
                    n_trials: int, var_sharpes: float) -> float:
    return probabilistic_sharpe(sr, expected_max_sharpe(var_sharpes, n_trials), t_obs,
                                skewness, kurt)


def deflated_sharpe_from_returns(returns: np.ndarray, n_trials: int,
                                 var_sharpes: float) -> dict[str, float]:
    """DSR for a per-period return series (e.g. daily strategy returns)."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    sr0 = expected_max_sharpe(var_sharpes, n_trials) if np.isfinite(var_sharpes) else float("nan")
    if r.size < 3:
        return {"sr": float("nan"), "sr0": sr0, "t_obs": r.size, "skew": float("nan"),
                "kurt": float("nan"), "dsr": float("nan")}
    sd = r.std(ddof=1)
    sr = r.mean() / sd if sd > 0 else float("nan")
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))
    return {"sr": sr, "sr0": sr0, "t_obs": r.size, "skew": g3, "kurt": g4,
            "dsr": probabilistic_sharpe(sr, sr0, r.size, g3, g4)}
