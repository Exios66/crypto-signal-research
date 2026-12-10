"""Honest variant log (runs.csv) and the pre-registered variant budget.

Every feature/horizon/threshold/market/symbol combination evaluated on development
data is appended here, including the ones that looked bad. The deflated Sharpe
uses the number of distinct variants and the variance of their Sharpes.
"""

from __future__ import annotations

import csv
import datetime as dt
import fcntl
from pathlib import Path

import numpy as np

from csr.config import REPO_ROOT

RUNS_CSV = REPO_ROOT / "results" / "runs.csv"
FIELDS = ["logged_at", "segment", "variant", "model", "feature", "horizon_s", "threshold",
          "market", "symbol", "mean_ic", "sharpe_daily", "n_days", "notes"]


class BudgetExceeded(RuntimeError):
    pass


def variant_key(model: str, feature: str, horizon_s: int, threshold: float | None,
                market: str, symbol: str) -> str:
    thr = "na" if threshold is None else repr(float(threshold))  # round-trip precision
    return f"{model}|{feature}|{horizon_s}s|thr={thr}|{market}|{symbol}"


def read_runs(path: Path = RUNS_CSV) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def n_variants(path: Path = RUNS_CSV, segment: str = "dev") -> int:
    return len({r["variant"] for r in read_runs(path) if r["segment"] == segment})


def log_run(row: dict, path: Path = RUNS_CSV, budget: int | None = None) -> None:
    """Append one row. Raises BudgetExceeded if it would push past ``budget`` variants.

    The budget check and the append happen under an exclusive lock on the file, so
    two processes cannot both slip in under the limit.
    """
    row = {k: row.get(k, "") for k in FIELDS}
    row["logged_at"] = row["logged_at"] or dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            existing = list(csv.DictReader(f))
            if budget is not None:
                seen = {r["variant"] for r in existing if r["segment"] == row["segment"]}
                if row["variant"] not in seen and len(seen) >= budget:
                    raise BudgetExceeded(
                        f"variant budget of {budget} used up; not logging {row['variant']}")
            f.seek(0, 2)
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if f.tell() == 0:
                w.writeheader()
            w.writerow(row)
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def sharpe_variance(path: Path = RUNS_CSV, segment: str = "dev") -> float:
    """Variance across variants of their (latest) daily Sharpe."""
    latest: dict[str, str] = {}
    for r in read_runs(path):  # rows are in logging order: the last one wins
        if r["segment"] == segment:
            latest[r["variant"]] = r["sharpe_daily"]
    vals = [float(x) for x in latest.values() if x not in ("", "nan", "NaN")]
    v = np.array([x for x in vals if np.isfinite(x)])
    return float(v.var(ddof=1)) if v.size > 1 else float("nan")
