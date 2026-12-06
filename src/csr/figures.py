"""Every chart in the report.

Static PNGs on a white surface (they render the same in GitHub's light and dark
themes). Colours: flow windows are one sequential blue ramp (short -> long window),
the other features take fixed categorical slots, and ridge is drawn in the text ink.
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
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GREEN, RED = "#257de0", "#f47230", "#00b894", "#008a17", "#ec4647"
FLOW_RAMP = {"flow_1s": "#a9cdf5", "flow_5s": "#6eaaec", "flow_30s": "#257de0", "flow_60s": "#0f4c94"}
MODEL_STYLE = {f"sign:{k}": (v, k) for k, v in FLOW_RAMP.items()} | {
    "sign:basis_z": (ORANGE, "basis_z"),
    "sign:large_rev": (GREEN, "large_rev"),
    "ridge:all": (INK, "ridge (all)"),
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2.0, "lines.markersize": 4,
})

PANELS = [("BTCUSDT", "spot"), ("BTCUSDT", "futures"), ("ETHUSDT", "spot"), ("ETHUSDT", "futures")]


def _finish(fig, out: Path, title: str | None = None) -> Path:
    if title:
        fig.suptitle(title, x=0.005, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.text(0.995, 0.995, CREDIT, ha="right", va="top", fontsize=7, color=INK_2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _panels(n_rows: int = 1, height: float = 2.9, sharey: bool = True):
    fig, axes = plt.subplots(n_rows, 4, figsize=(12, 0.6 + height * n_rows), sharey=sharey,
                             squeeze=False, layout="constrained")
    return fig, axes


def _legend_entries(axes):
    """Legend handles from the visible panel with the most entries."""
    best = ([], [])
    for ax in axes.flat:
        if ax.get_visible():
            h, lab = ax.get_legend_handles_labels()
            if len(h) > len(best[0]):
                best = (h, lab)
    return best


def ic_by_horizon(ic: pl.DataFrame, out: Path, label: str = "ret", title: str | None = None) -> Path:
    """Signal decay: mean daily IC with its bootstrap 95% interval, by horizon, per model."""
    ic = ic.filter(pl.col("label") == label)
    fig, axes = _panels()
    for ax, (sym, mkt) in zip(axes[0], PANELS, strict=True):
        g = ic.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt))
        if g.is_empty():
            ax.set_visible(False)
            continue
        for model, (color, name) in MODEL_STYLE.items():
            gm = g.filter(pl.col("model") == model).sort("horizon_s")
            if gm.is_empty():
                continue
            x = gm["horizon_s"].to_numpy()
            ax.plot(x, gm["mean_ic"], marker="o", color=color, label=name,
                    lw=2.4 if model == "ridge:all" else 1.6)
            ax.fill_between(x, gm["ic_lo"], gm["ic_hi"], color=color, alpha=0.10, lw=0)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 30, 60, 300], ["1", "5", "30", "60", "300"])
        ax.set_title(f"{sym.removesuffix('USDT')} {mkt}", loc="left")
        ax.set_xlabel("horizon (s)")
    axes[0][0].set_ylabel("mean daily Spearman IC")
    handles, labels = _legend_entries(axes)
    fig.legend(handles, labels, loc="outside lower center", ncol=7)
    return _finish(fig, out, title)


def skip_label_check(ic: pl.DataFrame, out: Path, model: str = "ridge:all") -> Path:
    """Ridge IC against the plain label and the skip-one-bar (bounce-free) label."""
    fig, axes = _panels()
    for ax, (sym, mkt) in zip(axes[0], PANELS, strict=True):
        g = ic.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt)
                      & (pl.col("model") == model))
        if g.is_empty():
            ax.set_visible(False)
            continue
        for label, color, name in (("ret", INK, "enter at bar t"),
                                   ("ret_skip1", ORANGE, "enter one bar later")):
            gl = g.filter(pl.col("label") == label).sort("horizon_s")
            x = gl["horizon_s"].to_numpy()
            ax.plot(x, gl["mean_ic"], marker="o", color=color, label=name)
            ax.fill_between(x, gl["ic_lo"], gl["ic_hi"], color=color, alpha=0.10, lw=0)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 30, 60, 300], ["1", "5", "30", "60", "300"])
        ax.set_title(f"{sym.removesuffix('USDT')} {mkt}", loc="left")
        ax.set_xlabel("horizon (s)")
    axes[0][0].set_ylabel("mean daily Spearman IC")
    handles, labels = _legend_entries(axes)
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    return _finish(fig, out, "Ridge IC with and without a one-bar entry delay")


def edge_vs_cost(strategy: pl.DataFrame, out: Path, quantile: float) -> Path:
    """Gross edge per trade against the round-trip cost, by horizon (the economic test)."""
    fig, axes = _panels(sharey=False)
    for ax, (sym, mkt) in zip(axes[0], PANELS, strict=True):
        g = strategy.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt)
                            & (pl.col("quantile") == quantile)).sort("horizon_s")
        if g.is_empty():
            ax.set_visible(False)
            continue
        x = np.arange(g.height)
        edge = g["gross_bps_per_trade"].to_numpy()
        cost = 2e4 * g["cost_rate"].to_numpy() if "cost_rate" in g.columns else None
        ax.bar(x, edge, width=0.6, color=BLUE, label="gross edge per trade")
        if cost is not None:
            ax.hlines(cost, x - 0.4, x + 0.4, color=RED, lw=2.0, label="round-trip cost")
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(x, [str(h) for h in g["horizon_s"]])
        ax.set_title(f"{sym.removesuffix('USDT')} {mkt}", loc="left")
        ax.set_xlabel("holding horizon (s)")
    axes[0][0].set_ylabel("basis points")
    handles, labels = _legend_entries(axes)
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    return _finish(fig, out, f"Gross edge per trade vs. cost (ridge, entry above the "
                             f"{quantile:.1%} quantile of |prediction|)")


def cumulative_pnl(daily: pl.DataFrame, out: Path, title: str) -> Path:
    """Cumulative gross P&L (left) and net P&L (right) of one variant, each on its own scale."""
    d = daily.sort("date")
    fig, (ax_g, ax_n) = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    x = np.arange(d.height)
    step = max(1, d.height // 6)
    thousands = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    ax_g.plot(x, 1e4 * np.cumsum(d["gross"].to_numpy()), color=BLUE, label="gross")
    for col, color, name in (("net", INK, "net of fees + half spread"),
                             ("net_2x", RED, "net, costs doubled")):
        ax_n.plot(x, 1e4 * np.cumsum(d[col].to_numpy()), color=color, label=name)
    for ax, sub in ((ax_g, "before costs"), (ax_n, "after costs")):
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(x[::step], [str(v)[5:] for v in d["date"].to_list()[::step]])
        ax.yaxis.set_major_formatter(thousands)
        ax.set_title(sub, loc="left")
        ax.set_xlabel("test day")
        ax.legend(loc="best", fontsize=8)
    ax_g.set_ylabel("cumulative P&L (bps of notional)")
    return _finish(fig, out, title)


def sharpe_deflation(dsr: pl.DataFrame, out: Path) -> Path:
    """Best daily Sharpe (gross and net) against SR_0, the expected best of N null variants."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
    rows = dsr.to_dicts()
    x = np.arange(len(rows))
    ax.bar(x - 0.18, [r["sharpe_daily"] for r in rows], width=0.34, color=BLUE,
           label="best variant, daily Sharpe")
    ax.bar(x + 0.18, [r["sr0"] for r in rows], width=0.34, color="#b3b3b3",
           label="SR₀: expected best of N zero-skill variants")
    for i, r in enumerate(rows):
        ax.annotate(f"DSR = {r['dsr']:.3f}", (i, max(r["sharpe_daily"], r["sr0"], 0)),
                    textcoords="offset points", xytext=(0, 6), ha="center", color=INK)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(x, [f"{r['pnl']}\n{r['symbol'].removesuffix('USDT')} {r['market']} "
                      f"{r['horizon_s']}s q={r['quantile']}" for r in rows])
    ax.set_ylabel("daily Sharpe ratio")
    fig.legend(loc="outside lower center", fontsize=8, ncol=2)
    ax.margins(y=0.15)
    n = rows[0]["n_trials"] if rows else 0
    return _finish(fig, out, f"Deflated Sharpe ratio (N = {n} variants)")


def ic_by_vol(tbl: pl.DataFrame, out: Path, model: str = "ridge:all") -> Path:
    """Mean daily ridge IC per volatility tercile, by horizon."""
    shades = {1: "#a9cdf5", 2: "#257de0", 3: "#0f4c94"}
    fig, axes = _panels()
    for ax, (sym, mkt) in zip(axes[0], PANELS, strict=True):
        g = tbl.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt)
                       & (pl.col("model") == model))
        if g.is_empty():
            ax.set_visible(False)
            continue
        hs = sorted(g["horizon_s"].unique().to_list())
        x = np.arange(len(hs))
        for k, (t, color) in enumerate(shades.items()):
            gt = dict(g.filter(pl.col("vol_tercile") == t).select("horizon_s", "mean_ic").iter_rows())
            ax.bar(x + (k - 1) * 0.26, [gt.get(h, np.nan) for h in hs], width=0.24, color=color,
                   label=["calm third", "middle third", "volatile third"][t - 1])
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(x, [str(h) for h in hs])
        ax.set_title(f"{sym.removesuffix('USDT')} {mkt}", loc="left")
        ax.set_xlabel("horizon (s)")
    axes[0][0].set_ylabel("mean daily Spearman IC")
    handles, labels = _legend_entries(axes)
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    return _finish(fig, out, "Ridge IC by day-volatility tercile")


def ic_by_day(daily: pl.DataFrame, summary: pl.DataFrame, out: Path, title: str) -> Path:
    """Daily IC bars for one model with the mean and its 95% bootstrap interval."""
    d = daily.sort("date")
    s = summary.row(0, named=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
    x = np.arange(d.height)
    ic = d["ic"].to_numpy()
    ax.bar(x, ic, width=0.7, color=np.where(ic >= 0, BLUE, "#9c9c9c"))
    ax.axhspan(s["ic_lo"], s["ic_hi"], color=BLUE, alpha=0.12, lw=0, label="95% interval of the mean")
    ax.axhline(s["mean_ic"], color=INK, lw=1.4, label=f"mean IC = {s['mean_ic']:+.4f}")
    ax.axhline(0, color=INK_2, lw=0.8)
    step = max(1, d.height // 10)
    ax.set_xticks(x[::step], [str(v)[5:] for v in d["date"].to_list()[::step]])
    ax.set_ylabel("daily Spearman IC")
    ax.legend(loc="best", fontsize=8)
    return _finish(fig, out, title)
