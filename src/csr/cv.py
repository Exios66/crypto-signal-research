"""Purged walk-forward splits by day, with an embargo (López de Prado, 2018, ch. 7).

For each test day k (after ``min_train_days``), training uses rows on all earlier
days, minus any row whose information window ``[ts, label_end]`` comes within
``embargo`` of the test day ``[day start, day end)``. Because labels look ahead,
a row late on day k-1 with a 300-second label would otherwise "see" day k.

Test rows are the rows of day k; with ``trim_test_labels`` those whose label runs
past the end of the day are dropped so each test day is self-contained.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

NS_PER_S = 1_000_000_000
NS_PER_DAY = 86_400 * NS_PER_S
EPOCH = dt.date(1970, 1, 1)


@dataclass(frozen=True)
class Fold:
    test_day: dt.date
    train_idx: np.ndarray
    test_idx: np.ndarray


def day_start_ns(d: dt.date) -> int:
    return (d - EPOCH).days * NS_PER_DAY


def walk_forward_splits(
    ts_ns: np.ndarray,
    label_end_ns: np.ndarray,
    days: list[dt.date],
    min_train_days: int = 5,
    embargo_s: int = 300,
    trim_test_labels: bool = True,
) -> list[Fold]:
    ts_ns = np.asarray(ts_ns, dtype=np.int64)
    label_end_ns = np.asarray(label_end_ns, dtype=np.int64)
    if ts_ns.shape != label_end_ns.shape:
        raise ValueError("ts and label_end must have the same shape")
    if np.any(label_end_ns < ts_ns):
        raise ValueError("label_end before ts")
    emb = embargo_s * NS_PER_S
    row_day = ts_ns // NS_PER_DAY
    day_ids = np.array([(d - EPOCH).days for d in days], dtype=np.int64)
    in_window = np.isin(row_day, day_ids)

    folds = []
    for k in range(min_train_days, len(days)):
        t0 = day_start_ns(days[k])
        t1 = t0 + NS_PER_DAY
        earlier = in_window & (row_day < day_ids[k])
        # Purge + embargo: drop training rows whose [ts, label_end] meets [t0 - emb, t1 + emb).
        overlaps = (label_end_ns >= t0 - emb) & (ts_ns < t1 + emb)
        train = earlier & ~overlaps
        test = row_day == day_ids[k]
        if trim_test_labels:
            test &= label_end_ns <= t1
        folds.append(Fold(days[k], np.flatnonzero(train), np.flatnonzero(test)))
    return folds


def check_fold(fold: Fold, ts_ns: np.ndarray, label_end_ns: np.ndarray, embargo_s: int) -> None:
    """Raise if any training row's label window reaches into the embargoed test day."""
    t0 = day_start_ns(fold.test_day)
    t1 = t0 + NS_PER_DAY
    emb = embargo_s * NS_PER_S
    tr_start, tr_end = ts_ns[fold.train_idx], label_end_ns[fold.train_idx]
    bad = (tr_end >= t0 - emb) & (tr_start < t1 + emb)
    if bad.any():
        raise AssertionError(f"{bad.sum()} training rows overlap test day {fold.test_day}")
    if np.intersect1d(fold.train_idx, fold.test_idx).size:
        raise AssertionError("train and test share rows")
