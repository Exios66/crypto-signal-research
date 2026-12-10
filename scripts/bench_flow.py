"""Benchmark rolling flow imbalance: polars (pipeline), NumPy reference, C via ctypes.

    make bench        (builds the C module first)

Uses synthetic 1-second bars the size of the 40-day development window (3,456,000
rows) so it runs without the data. Prints the best of 3 runs per window.
"""

from __future__ import annotations

import platform
import time

import numpy as np
import polars as pl

from csr import native
from csr.features.flow import flow_imbalance, flow_imbalance_np

N = 40 * 86_400


def best_of(fn, reps: int = 3) -> float:
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def main() -> None:
    rng = np.random.default_rng(0)
    active = rng.random(N) < 0.3
    buy = np.where(active & (rng.random(N) < 0.5), rng.lognormal(-3, 1.5, N), 0.0)
    sell = np.where(active & (rng.random(N) < 0.5), rng.lognormal(-3, 1.5, N), 0.0)
    bars = pl.DataFrame({"ts": np.arange(N), "buy_vol": buy, "sell_vol": sell})
    print(f"{platform.machine()} {platform.system()}, {N:,} bars; best of 3, seconds")
    print(f"{'window':>6} {'polars':>8} {'numpy':>8} {'C':>8} {'C vs numpy':>11} {'identical':>10}")
    for w in (1, 5, 30, 60):
        tp = best_of(lambda w=w: flow_imbalance(bars, [w]))
        tn = best_of(lambda w=w: flow_imbalance_np(buy, sell, w))
        tc = best_of(lambda w=w: native.flow_imbalance_c(buy, sell, w))
        same = np.array_equal(native.flow_imbalance_c(buy, sell, w), flow_imbalance_np(buy, sell, w))
        print(f"{w:>6} {tp:>8.3f} {tn:>8.3f} {tc:>8.3f} {tn / tc:>10.1f}x {str(same):>10}")


if __name__ == "__main__":
    main()
