"""test_cv: no training row's label window overlaps a test day; embargo respected."""

import datetime as dt

import numpy as np
import pytest

from csr.cv import NS_PER_DAY, NS_PER_S, check_fold, day_start_ns, walk_forward_splits
from csr.labels import label_end

DAYS = [dt.date(2026, 11, 1) + dt.timedelta(days=i) for i in range(6)]
STEP = 10  # one row every 10 seconds keeps the test fast


@pytest.fixture
def grid():
    t0 = day_start_ns(DAYS[0])
    return t0 + np.arange(0, len(DAYS) * NS_PER_DAY, STEP * NS_PER_S, dtype=np.int64)


@pytest.mark.parametrize("h", [1, 60, 300])
def test_purge_and_embargo(grid, h):
    emb = 300
    le = label_end(grid, h)
    folds = walk_forward_splits(grid, le, DAYS, min_train_days=2, embargo_s=emb)
    assert [f.test_day for f in folds] == DAYS[2:]
    for f in folds:
        check_fold(f, grid, le, emb)
        t0 = day_start_ns(f.test_day)
        # no training label ends inside [t0 - embargo, t0 + 1 day + embargo)
        assert np.all(le[f.train_idx] < t0 - emb * NS_PER_S)
        # walk forward: training rows strictly before the test day
        assert grid[f.train_idx].max() < t0
        # test rows are the test day, with labels that end inside it
        assert np.all((grid[f.test_idx] >= t0) & (grid[f.test_idx] < t0 + NS_PER_DAY))
        assert np.all(le[f.test_idx] <= t0 + NS_PER_DAY)
        # purging removed exactly the rows near the boundary, nothing more
        last_kept = grid[f.train_idx].max()
        assert t0 - last_kept <= (h + 1 + emb + STEP) * NS_PER_S


def test_expanding_window(grid):
    le = label_end(grid, 5)
    folds = walk_forward_splits(grid, le, DAYS, min_train_days=1, embargo_s=300)
    sizes = [f.train_idx.size for f in folds]
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)


def test_check_fold_catches_leak(grid):
    le = label_end(grid, 300)
    f = walk_forward_splits(grid, le, DAYS, min_train_days=2, embargo_s=300)[0]
    t0 = day_start_ns(f.test_day)
    leaky = np.flatnonzero((grid < t0) & (grid >= t0 - 60 * NS_PER_S))
    bad = type(f)(f.test_day, np.concatenate([f.train_idx, leaky]), f.test_idx)
    with pytest.raises(AssertionError):
        check_fold(bad, grid, le, 300)


def test_ridge_with_no_complete_training_rows_predicts_nan():
    from csr.models import RidgeModel

    X = np.column_stack([np.ones(5), np.full(5, np.nan)])
    m = RidgeModel().fit(X, np.arange(5.0))
    assert np.all(np.isnan(m.predict(np.ones((3, 2)))))
