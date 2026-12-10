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
    """Credit line below everything else (tight bbox grows to include it)."""
    fig.canvas.draw()
    bottom = min(ax.get_tightbbox().transformed(fig.transFigure.inverted()).y0
                 for ax in fig.axes if ax.get_visible())
    fig.text(0.99, bottom - 0.02, CREDIT, ha="right", va="top", fontsize=7, color="0.45")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def ic_by_horizon(ic: pl.DataFrame, out: Path, model_prefix: str = "sign:") -> Path:
    """Signal decay: mean daily IC (with bootstrap interval) against horizon, per feature."""
    sel = ic.filter(pl.col("model").str.starts_with(model_prefix))
    groups = sel.partition_by(["symbol", "market"], as_dict=True)
    # one colour per feature in every panel, one legend for all of them
    colour = {m: f"C{i}" for i, m in enumerate(sorted(sel["model"].unique().to_list()))}
    n = len(groups)
    fig, axes = plt.subplots(1, max(n, 1), figsize=(4 * max(n, 1), 3.4), sharey=True, squeeze=False)
    for ax, ((sym, mkt), g) in zip(axes[0], sorted(groups.items()), strict=False):
        for model, gm in sorted(g.partition_by("model", as_dict=True).items()):
            gm = gm.sort("horizon_s")
            x = gm["horizon_s"].to_numpy()
            c = colour[model[0]]
            ax.plot(x, gm["mean_ic"], marker="o", color=c)
            ax.fill_between(x, gm["ic_lo"], gm["ic_hi"], color=c, alpha=0.12)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(f"{sym} {mkt}")
        ax.set_xlabel("horizon (s)")
    axes[0][0].set_ylabel("mean daily Spearman IC")
    handles = [plt.Line2D([], [], color=c, marker="o", label=m.removeprefix(model_prefix))
               for m, c in colour.items()]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.55), fontsize=8,
               frameon=False)
    fig.tight_layout()
    return _finish(fig, out)


def daily_ic_panels(daily: pl.DataFrame, summary: pl.DataFrame, study, out: Path,
                    horizon: int = 60) -> Path:
    """IC by day with the mean and its bootstrap interval, one panel per hypothesis.

    Uses the futures market (where all three signs are registered), both symbols,
    and one horizon; the flow feature shown is the 5-second window.
    """
    models = ["sign:flow_5s", "sign:basis_z", "sign:large_rev", "ridge:all"]
    syms = study["data"]["symbols"]
    fig, axes = plt.subplots(len(syms), len(models), figsize=(3.6 * len(models), 2.6 * len(syms)),
                             sharey=True, squeeze=False)
    for i, sym in enumerate(syms):
        for j, model in enumerate(models):
            ax = axes[i][j]
            sel = (pl.col("symbol") == sym) & (pl.col("market") == "futures") \
                & (pl.col("horizon_s") == horizon) & (pl.col("model") == model)
            d = daily.filter(sel).sort("date")
            s = summary.filter(sel)
            if d.height == 0 or s.height == 0:
                ax.set_axis_off()
                continue
            x = np.arange(d.height)
            ax.bar(x, d["ic"].to_numpy(), color="0.6", width=0.8)
            lo, hi, mean = s["ic_lo"][0], s["ic_hi"][0], s["mean_ic"][0]
            ax.axhspan(lo, hi, color="C0", alpha=0.18, lw=0)
            ax.axhline(mean, color="C0", lw=1.2)
            ax.axhline(0, color="0.2", lw=0.6)
            ax.set_title(f"{sym} futures {horizon}s\n{model}", fontsize=8)
            ticks = x[:: max(1, len(x) // 6)]
            ax.set_xticks(ticks, [str(d["date"][int(k)])[5:] for k in ticks], fontsize=6)
        axes[i][0].set_ylabel("daily Spearman IC")
    fig.suptitle("Daily IC; band = 95% block-bootstrap interval of the mean", fontsize=9)
    fig.tight_layout(h_pad=1.5)
    return _finish(fig, out)


def gross_vs_net(dates: list, gross: np.ndarray, net: np.ndarray, out: Path,
                 title: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(dates, np.cumsum(gross), label="gross")
    ax.plot(dates, np.cumsum(net), label="net of taker fee and half spread")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_ylabel("cumulative P&L / notional")
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    return _finish(fig, out)


def sharpe_deflation(sr: float, sr0: float, dsr: float, n_variants: int, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.4, 3))
    ax.bar(["best variant\n(daily SR, net)", f"SR$_0$: expected max of\n{n_variants} null variants"],
           [sr, sr0], color=["C0", "0.6"])
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_ylabel("daily Sharpe")
    ax.set_title(f"deflated Sharpe ratio = {dsr:.2f}", fontsize=9)
    fig.tight_layout()
    return _finish(fig, out)
