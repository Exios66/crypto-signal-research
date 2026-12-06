"""Every chart on the case-study page.

Each chart carries the data credit: derived charts are licensed CC BY-NC-SA 4.0,
the same as the Binance Vision data they come from.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

CREDIT = "Contains data from Binance Vision, CC BY-NC-SA 4.0"


def _finish(fig, out: Path) -> Path:
    fig.text(0.99, 0.01, CREDIT, ha="right", va="bottom", fontsize=7, color="0.45")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def ic_by_horizon(ic: pl.DataFrame, out: Path, model_prefix: str = "sign:") -> Path:
    """Signal decay: mean daily IC (with bootstrap interval) against horizon, per feature."""
    groups = ic.filter(pl.col("model").str.starts_with(model_prefix)).partition_by(
        ["symbol", "market"], as_dict=True)
    n = len(groups)
    fig, axes = plt.subplots(1, max(n, 1), figsize=(4 * max(n, 1), 3.4), sharey=True, squeeze=False)
    for ax, ((sym, mkt), g) in zip(axes[0], sorted(groups.items()), strict=False):
        for model, gm in sorted(g.partition_by("model", as_dict=True).items()):
            gm = gm.sort("horizon_s")
            x = gm["horizon_s"].to_numpy()
            ax.plot(x, gm["mean_ic"], marker="o", label=model[0].removeprefix(model_prefix))
            ax.fill_between(x, gm["ic_lo"], gm["ic_hi"], alpha=0.12)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(f"{sym} {mkt}")
        ax.set_xlabel("horizon (s)")
    axes[0][0].set_ylabel("mean daily Spearman IC")
    axes[0][-1].legend(fontsize=7, frameon=False)
    return _finish(fig, out)


def holdout_ic_by_day(days: np.ndarray, ic: np.ndarray, ci: tuple[float, float], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(np.arange(len(ic)), ic, color="0.55")
    ax.axhspan(*ci, color="C0", alpha=0.2, label="95% interval of the mean")
    ax.axhline(np.nanmean(ic), color="C0", lw=1.2, label="mean")
    ax.axhline(0, color="0.2", lw=0.8)
    ax.set_xticks(np.arange(len(ic)), [str(d)[5:] for d in days], rotation=90, fontsize=7)
    ax.set_ylabel("daily Spearman IC")
    ax.legend(fontsize=7, frameon=False)
    return _finish(fig, out)


def gross_vs_net(gross: np.ndarray, net: np.ndarray, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(np.cumsum(gross), label="gross")
    ax.plot(np.cumsum(net), label="net of fees and half-spread")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xlabel("day")
    ax.set_ylabel("cumulative P&L / notional")
    ax.legend(fontsize=7, frameon=False)
    return _finish(fig, out)


def sharpe_deflation(sr: float, sr0: float, dsr: float, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(["best variant SR", "SR_0 (expected max\nof N null variants)"], [sr, sr0],
           color=["C0", "0.6"])
    ax.set_ylabel("daily Sharpe")
    ax.set_title(f"deflated Sharpe = {dsr:.2f}")
    return _finish(fig, out)
