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


def _cell(sym: str, mkt: str) -> str:
    return f"{sym.removesuffix('USDT')} {mkt}"


def dev_vs_holdout(dev: pl.DataFrame, hold: pl.DataFrame, out: Path) -> Path:
    """Out-of-sample stability: each cell's holdout IC against its development IC."""
    keys = ["symbol", "market", "model", "horizon_s"]
    d = dev.filter(pl.col("label") == "ret").select(*keys, pl.col("mean_ic").alias("dev"))
    h = hold.filter(pl.col("label") == "ret").select(*keys, pl.col("mean_ic").alias("hold"),
                                                       "ic_lo", "ic_hi")
    j = d.join(h, on=keys, how="inner")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained", sharex=True,
                             sharey=True)
    lim = max(0.02, float(j.select(pl.max_horizontal(pl.col("dev").abs().max(),
                                                     pl.col("hold").abs().max())).item()) * 1.1)
    for ax, mkt in zip(axes, ("spot", "futures"), strict=True):
        g = j.filter(pl.col("market") == mkt)
        ax.plot([-lim, lim], [-lim, lim], color=INK_2, lw=0.8, ls="--", label="holdout = development")
        ax.axhline(0, color=GRID, lw=0.8)
        ax.axvline(0, color=GRID, lw=0.8)
        for model, (color, name) in MODEL_STYLE.items():
            gm = g.filter(pl.col("model") == model)
            if gm.is_empty():
                continue
            for sym, marker in (("BTCUSDT", "o"), ("ETHUSDT", "D")):
                gs = gm.filter(pl.col("symbol") == sym)
                ax.vlines(gs["dev"], gs["ic_lo"], gs["ic_hi"], color=color, lw=0.8, alpha=0.5)
                ax.scatter(gs["dev"], gs["hold"], s=26, marker=marker, color=color,
                           edgecolor="white", linewidth=0.8, zorder=3,
                           label=name if sym == "BTCUSDT" else None)
        r = np.corrcoef(g["dev"], g["hold"])[0, 1] if g.height > 2 else np.nan
        ax.set_title(f"{mkt}  (n = {g.height} cells, Pearson r = {r:.2f})", loc="left")
        ax.set_xlabel("development mean daily IC")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
    axes[0].set_ylabel("holdout mean daily IC (95% interval)")
    handles, labels = _legend_entries(axes[np.newaxis, :])
    handles += [plt.Line2D([], [], marker=m, ls="", color=INK_2, label=s)
                for m, s in (("o", "BTC"), ("D", "ETH"))]
    fig.legend(handles, labels + ["BTC", "ETH"], loc="outside lower center", ncol=5, fontsize=8)
    return _finish(fig, out, "Development vs holdout IC, every model x horizon x symbol")


FAMILY_OF = {"H1 flow (5 s window)": ("sign:flow_5s", ("spot", "futures")),
             "H2 basis, futures (−)": ("sign:basis_z", ("futures",)),
             "H3 large-trade reversal (−)": ("sign:large_rev", ("spot", "futures")),
             "H4 basis, spot (+)": ("sign:basis_z", ("spot",))}


def hypothesis_forest(ic: pl.DataFrame, verdict, out: Path, title: str) -> Path:
    """One column per hypothesis: IC and 95% interval by cell and horizon, coloured by the
    pre-registered verdict (registered sign / wrong sign / interval spans zero)."""
    ic = ic.filter(pl.col("label") == "ret")
    style = {"yes": (BLUE, "o", "interval excludes 0, registered sign"),
             "wrong sign": (RED, "X", "interval excludes 0, wrong sign"),
             "no": ("#9c9c9c", "o", "interval includes 0")}
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 5.2), layout="constrained")
    seen = set()
    for ax, (hname, (model, mkts)) in zip(axes, FAMILY_OF.items(), strict=True):
        ticks, ylabels, y = [], [], 0.0
        for sym, mkt in PANELS:
            if mkt not in mkts:
                continue
            g = ic.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt)
                          & (pl.col("model") == model)).sort("horizon_s")
            for r in g.iter_rows(named=True):
                v = verdict(r, mkt)
                color, marker, lab = style[v]
                ax.hlines(y, r["ic_lo"], r["ic_hi"], color=color, lw=1.6)
                ax.scatter(r["mean_ic"], y, color=color, marker=marker, s=30, zorder=3,
                           label=lab if v not in seen else None)
                seen.add(v)
                ticks.append(y)
                ylabels.append(f"{_cell(sym, mkt)}  {r['horizon_s']}s")
                y -= 1
            y -= 0.6
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.set_yticks(ticks, ylabels, fontsize=7.5)
        ax.grid(axis="y", visible=False)
        ax.set_title(hname, loc="left", fontsize=9.5)
        ax.set_xlabel("mean daily IC")
    order = [style[k][2] for k in ("yes", "wrong sign", "no")]
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    pairs = sorted(zip(handles, labels, strict=True), key=lambda p: order.index(p[1]))
    fig.legend([p[0] for p in pairs], [p[1] for p in pairs], loc="outside lower center", ncol=3)
    return _finish(fig, out, title)


def ic_timeline(daily: pl.DataFrame, holdout_start, out: Path, horizon: int = 5,
                model: str = "ridge:all", window: int = 5) -> Path:
    """Daily ridge IC over every out-of-sample day, development and holdout, with a rolling mean."""
    d = daily.filter((pl.col("label") == "ret") & (pl.col("model") == model)
                     & (pl.col("horizon_s") == horizon))
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.6), layout="constrained", sharex=True)
    for ax, (sym, mkt) in zip(axes.flat, PANELS, strict=True):
        g = d.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt)).sort("date")
        if g.is_empty():
            ax.set_visible(False)
            continue
        dates = g["date"].to_list()
        ic = g["ic"].to_numpy()
        ax.axvspan(holdout_start, dates[-1] + (dates[1] - dates[0]) / 2, color=ORANGE, alpha=0.08,
                   lw=0, label="holdout (opened once)")
        ax.bar(dates, ic, width=0.75, color=np.where(ic >= 0, "#a9cdf5", "#c8c8c8"),
               label="daily IC")
        roll = g["ic"].rolling_mean(window, min_samples=window).to_numpy()
        ax.plot(dates, roll, color=INK, lw=1.8, label=f"{window}-day rolling mean")
        for seg, color in (("dev", BLUE), ("holdout", ORANGE)):
            gs = g.filter(pl.col("segment") == seg)
            if gs.height:
                m = gs["ic"].mean()
                ax.hlines(m, gs["date"].min(), gs["date"].max(), color=color, lw=1.4, ls="--",
                          label=f"{'development' if seg == 'dev' else 'holdout'} mean")
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_title(_cell(sym, mkt), loc="left")
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
    for ax in axes[:, 0]:
        ax.set_ylabel("daily Spearman IC")
    handles, labels = _legend_entries(axes)
    fig.legend(handles, labels, loc="outside lower center", ncol=5)
    return _finish(fig, out, f"Daily IC of ridge at {horizon} s on every out-of-sample day")


def break_even_heatmap(be: pl.DataFrame, out: Path) -> Path:
    """Share of the one-way cost covered by each variant's gross edge (break-even cost / cost)."""
    hs = sorted(be["horizon_s"].unique().to_list())
    qs = sorted(be["quantile"].unique().to_list())
    rows = [(sym, mkt, q) for sym, mkt in PANELS for q in qs]
    share = np.full((len(rows), len(hs)), np.nan)
    text = np.full((len(rows), len(hs)), "", dtype=object)
    for i, (sym, mkt, q) in enumerate(rows):
        g = be.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt) & (pl.col("quantile") == q))
        for r in g.iter_rows(named=True):
            j = hs.index(r["horizon_s"])
            share[i, j] = r["break_even_bps"] / r["cost_bps"]
            text[i, j] = f"{r['break_even_bps']:.2f}"
    fig, ax = plt.subplots(figsize=(7.2, 6.4), layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", ["#ffffff", "#a9cdf5", "#257de0", "#0f4c94"])
    vmax = max(0.05, float(np.nanmax(np.clip(share, 0, None))))
    im = ax.imshow(np.clip(share, 0, None), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(hs)):
            if text[i, j]:
                dark = share[i, j] > 0.6 * vmax
                ax.text(j, i, text[i, j], ha="center", va="center", fontsize=8,
                        color="white" if dark else INK)
    ax.set_xticks(range(len(hs)), [str(h) for h in hs])
    ax.set_yticks(range(len(rows)), [f"{_cell(s, m)}  q={q:g}" for s, m, q in rows], fontsize=8)
    for k in range(1, 4):
        ax.axhline(k * len(qs) - 0.5, color="white", lw=2)
    ax.grid(False)
    ax.set_xlabel("holding horizon (s)")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("break-even one-way cost / actual one-way cost")
    cb.outline.set_visible(False)
    return _finish(fig, out, "Break-even one-way cost per variant, bps (colour: share of the actual cost)")


def lead_lag(ll: pl.DataFrame, out: Path) -> Path:
    """Cross-correlation of 1-second futures and spot returns at non-zero lags, per segment.

    Lag 0 (the contemporaneous correlation, about 0.85) is printed, not drawn, so the
    asymmetry between the two sides stays visible."""
    syms = sorted(ll["symbol"].unique().to_list())
    segs = [s for s in ("dev", "holdout") if s in set(ll["segment"])]
    fig, axes = plt.subplots(1, len(syms), figsize=(10, 3.6), layout="constrained", sharey=True,
                             squeeze=False)
    width = 0.8 / len(segs)
    for ax, sym in zip(axes[0], syms, strict=True):
        notes = []
        for i, seg in enumerate(segs):
            color, name = (BLUE, "development") if seg == "dev" else (ORANGE, "holdout")
            g = ll.filter((pl.col("symbol") == sym) & (pl.col("segment") == seg)).sort("lag_s")
            nz = g.filter(pl.col("lag_s") != 0)
            ax.bar(nz["lag_s"] + (i - (len(segs) - 1) / 2) * width, nz["corr"], width=width * 0.9,
                   color=color, label=name)
            lead = nz.filter(pl.col("lag_s") > 0)["corr"].sum()
            lag = nz.filter(pl.col("lag_s") < 0)["corr"].sum()
            c0 = g.filter(pl.col("lag_s") == 0)["corr"].item()
            notes.append(f"{name}: lag 0 = {c0:.2f}\n  Σ k>0 = {lead:.2f},  Σ k<0 = {lag:.2f}")
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(range(-10, 11, 2))
        ax.set_title(sym.removesuffix("USDT"), loc="left")
        ax.set_xlabel("lag k (s):  corr(futures return at t, spot return at t + k)")
        ax.text(0.98, 0.97, "futures lead →", transform=ax.transAxes, ha="right", va="top",
                color=INK_2, fontsize=8)
        ax.text(0.02, 0.97, "← spot leads", transform=ax.transAxes, ha="left", va="top",
                color=INK_2, fontsize=8)
        ax.text(0.02, 0.86, "\n".join(notes), transform=ax.transAxes, ha="left", va="top",
                color=INK, fontsize=7.5)
    axes[0][0].set_ylabel("mean daily correlation")
    handles, labels = _legend_entries(axes)
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    return _finish(fig, out, "Lead-lag of 1-second returns: futures vs spot (lag 0 omitted)")


def daily_activity(act: pl.DataFrame, holdout_start, out: Path, gap_s: float = 60.0) -> Path:
    """Trades and notional per day and market over the whole window; days with a gap
    between trades longer than ``gap_s`` (an exchange outage) are marked."""
    outages = sorted(set(act.filter(pl.col("max_gap_s") > gap_s)["date"].to_list())) \
        if "max_gap_s" in act.columns else []
    colors = {("BTCUSDT", "spot"): "#a9cdf5", ("BTCUSDT", "futures"): BLUE,
              ("ETHUSDT", "spot"): "#fbc39f", ("ETHUSDT", "futures"): ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained", sharex=True)
    for ax, col, ylab, scale in ((axes[0], "trades", "aggTrades per day (millions)", 1e-6),
                                 (axes[1], "notional", "notional per day (USD bn, log)", 1e-9)):
        for (sym, mkt), color in colors.items():
            g = act.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt)).sort("date")
            ax.plot(g["date"], g[col] * scale, color=color, lw=1.8, label=_cell(sym, mkt))
        last = act["date"].max()
        ax.axvspan(holdout_start, last, color=INK_2, alpha=0.07, lw=0, label="holdout days")
        for k, day in enumerate(outages):
            ax.axvline(day, color=RED, lw=1, ls=":",
                       label=f"day with a trading gap > {gap_s:.0f} s (masked)" if k == 0 else None)
        ax.set_ylabel(ylab)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_ylim(bottom=0)
    handles, labels = _legend_entries(axes[np.newaxis, :])
    fig.legend(handles, labels, loc="outside lower center", ncol=6)
    return _finish(fig, out, "Data: daily activity per market, 60 days")
