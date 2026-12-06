"""Deliberately simple models: sign rule, one-variable OLS, ridge on all features.

Every model is fit on training rows only (scaling included) and returns
predictions for test rows; nothing fancier until these are understood.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from csr.cv import Fold


def _finite_rows(X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    ok = np.all(np.isfinite(X), axis=1)
    if y is not None:
        ok &= np.isfinite(y)
    return ok


@dataclass
class SignModel:
    """Prediction = expected sign x feature. No fitting: the sign is pre-registered."""

    expected_sign: float = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> SignModel:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.expected_sign * X[:, 0]


@dataclass
class UnivariateOLS:
    intercept_: float = 0.0
    slope_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> UnivariateOLS:
        ok = _finite_rows(X, y)
        x, yy = X[ok, 0], y[ok]
        if x.size < 2 or np.var(x) == 0:
            self.intercept_, self.slope_ = float(np.mean(yy)) if yy.size else 0.0, 0.0
            return self
        self.slope_, self.intercept_ = np.polyfit(x, yy, 1)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept_ + self.slope_ * X[:, 0]


@dataclass
class RidgeModel:
    alpha: float = 1.0
    pipe: object = field(default=None, repr=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeModel:
        ok = _finite_rows(X, y)
        if ok.sum() <= X.shape[1]:
            self.pipe = None  # not enough complete rows (e.g. a feature still warming up)
            return self
        self.pipe = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.pipe.fit(X[ok], y[ok])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.full(X.shape[0], np.nan)
        ok = _finite_rows(X)
        if self.pipe is not None and ok.any():
            out[ok] = self.pipe.predict(X[ok])
        return out


def walk_forward_predict(make_model: Callable[[], object], X: np.ndarray, y: np.ndarray,
                         folds: list[Fold]) -> np.ndarray:
    """Out-of-sample predictions; rows never in a test fold stay NaN."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    pred = np.full(X.shape[0], np.nan)
    for f in folds:
        m = make_model().fit(X[f.train_idx], y[f.train_idx])
        p = m.predict(X[f.test_idx])
        pred[f.test_idx] = np.where(np.all(np.isfinite(X[f.test_idx]), axis=1), p, np.nan)
    return pred
