"""Charts for the toxicity playground, in the style of :mod:`csr.figures` (same palette,
white surface and data credit). Two series throughout: BTC in categorical slot 1 (blue),
ETH in slot 2 (orange); each chart names them in a legend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from csr.figures import BLUE, INK_2, ORANGE, _finish, plt

SYMBOLS = {"BTCUSDT": (BLUE, "o", "BTC perp"), "ETHUSDT": (ORANGE, "s", "ETH perp")}
HORIZONS = [5, 30, 60, 300]


def ic_forest(ic: pl.DataFrame, out: Path) -> Path:
    """Mean daily IC of each oriented indicator with the adverse markout, 95% interval,
    one panel per markout horizon. Right of zero = the indicator flags fills that go bad."""
    order = (ic.filter(pl.col("horizon_s") == 30).group_by("indicator")
             .agg(pl.col("mean_ic").mean()).sort("mean_ic")["indicator"].to_list())
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.6), sharey=True, sharex=True,
                             layout="constrained")
    for ax, h in zip(axes, HORIZONS, strict=True):
        for k, (sym, (color, marker, name)) in enumerate(SYMBOLS.items()):
            g = ic.filter((pl.col("symbol") == sym) & (pl.col("horizon_s") == h))
            for r in g.iter_rows(named=True):
                y = order.index(r["indicator"]) + (0.15 if k == 0 else -0.15)
                ax.hlines(y, r["ic_lo"], r["ic_hi"], color=color, lw=1.6)
                ax.scatter(r["mean_ic"], y, color=color, marker=marker, s=26, zorder=3,
                           edgecolor="white", linewidth=0.8,
                           label=name if r["indicator"] == order[0] else None)
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.set_yticks(range(len(order)), order, fontsize=8)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"markout {h} s", loc="left", fontsize=9.5)
        ax.set_xlabel("daily IC with adverse markout")
        ax.set_xticks([-0.05, 0.0, 0.05])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2)
    return _finish(fig, out, "Which pre-fill indicators flag toxic passive fills "
                   f"({ic['n_days'].max()} days, 95% interval)")


def calibration(cal: pl.DataFrame, out: Path, model: str = "ridge_winsor") -> Path:
    """Walk-forward ridge score: predicted vs realized adverse markout by score decile."""
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4), layout="constrained")
    for ax, h in zip(axes, HORIZONS, strict=True):
        g = cal.filter((pl.col("horizon_s") == h) & (pl.col("model") == model))
        if g.is_empty():
            ax.set_visible(False)
            continue
        lo = min(g["predicted_adverse_bps"].min(), g["realized_adverse_bps"].min())
        hi = max(g["predicted_adverse_bps"].max(), g["realized_adverse_bps"].max())
        ax.plot([lo, hi], [lo, hi], color=INK_2, lw=0.8, ls="--")
        for sym, (color, marker, name) in SYMBOLS.items():
            s = g.filter(pl.col("symbol") == sym).sort("decile")
            ax.plot(s["predicted_adverse_bps"], s["realized_adverse_bps"], color=color, lw=2,
                    marker=marker, markersize=5, markeredgecolor="white", label=name)
        ax.set_title(f"markout {h} s", loc="left", fontsize=9.5)
        ax.set_xlabel("predicted adverse (bp)")
    axes[0].set_ylabel("realized adverse (bp)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2)
    return _finish(fig, out, f"Toxicity score ({model}) out of sample: deciles vs the diagonal")


def skip_gain(sk: pl.DataFrame, out: Path, model: str = "ridge_winsor") -> Path:
    """Selection gain of skipping high-score fills over skipping the same share at random
    (bp per posted fill, 95% day-bootstrap). Zero = the score picks fills no better than chance."""
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=False, layout="constrained")
    for ax, h in zip(axes, HORIZONS, strict=True):
        for k, (sym, (color, marker, name)) in enumerate(SYMBOLS.items()):
            g = sk.filter((pl.col("symbol") == sym) & (pl.col("horizon_s") == h)
                          & (pl.col("model") == model)) \
                .sort("skip_above_quantile")
            x = np.arange(g.height) + (-0.1 if k == 0 else 0.1)
            ax.vlines(x, g["selection_ci_lo"], g["selection_ci_hi"], color=color, lw=1.6)
            ax.scatter(x, g["selection_gain_bps"], color=color, marker=marker, s=26,
                       zorder=3, edgecolor="white", linewidth=0.8, label=name)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(range(3), ["skip top 50%", "top 20%", "top 10%"], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"markout {h} s", loc="left", fontsize=9.5)
    axes[0].set_ylabel("gain over random skip, bp per fill")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2)
    return _finish(fig, out, f"Skip rule ({model}): does the score pick the bad fills? (test days only)")


def all_figures(res: Path) -> list[Path]:
    fig_dir = res / "figures"
    return [
        ic_forest(pl.read_csv(res / "indicator_ic.csv"), fig_dir / "ic_forest.png"),
        calibration(pl.read_csv(res / "score_calibration.csv"), fig_dir / "calibration.png"),
        skip_gain(pl.read_csv(res / "skip_rule.csv"), fig_dir / "skip_gain.png"),
    ]
