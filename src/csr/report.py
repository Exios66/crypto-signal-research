"""Figures and ``results/summary.md``: every number in the write-up, regenerated from results/.

Nothing here computes a statistic; it only formats the CSVs written by the
``eval``, ``search`` and ``holdout`` steps, so the report cannot drift from them.
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import polars as pl

from csr import figures
from csr.config import Study
from csr.features import hypothesis, registered_sign

log = logging.getLogger("csr.report")


def _fmt(v: float, nd: int = 4, signed: bool = True) -> str:
    if v is None or v != v:
        return "n/a"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if i else "---"
                                                           for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def verdict(row: dict, market: str) -> str:
    """Pre-registered rule: the 95% interval excludes zero with the expected sign."""
    model = row["model"]
    if not model.startswith("sign:"):
        sign = 1.0  # ridge fits its own sign; a useful forecast has positive IC
    else:
        sign = registered_sign(model.removeprefix("sign:"), market)
    lo, hi = row["ic_lo"], row["ic_hi"]
    if lo > 0:
        return "yes" if sign > 0 else "wrong sign"
    if hi < 0:
        return "yes" if sign < 0 else "wrong sign"
    return "no"


def passes(row: dict) -> bool:
    return verdict(row, row["market"]) == "yes"


def hypothesis_rows(ic: pl.DataFrame) -> list[list[str]]:
    """Pre-registered rule (PREREGISTRATION.md section 6): a feature is supported if its
    interval excludes zero with the registered sign at >= 2 horizons in >= 3 of 4 symbol x
    market cells (all cells when the hypothesis covers only two); H1 needs >= 2 of its 4
    flow windows supported."""
    ic = ic.filter((pl.col("label") == "ret") & pl.col("model").str.starts_with("sign:"))
    by_feature: dict[str, tuple[str, list[str], bool]] = {}
    for model in figures.MODEL_STYLE:
        feat = model.removeprefix("sign:")
        g = ic.filter(pl.col("model") == model)
        if g.is_empty() or model == "ridge:all":
            continue
        for hyp in sorted({hypothesis(feat, m) for m in g["market"].unique()} - {None}):
            cells, n_ok = [], 0
            for sym, mkt in figures.PANELS:
                if hypothesis(feat, mkt) != hyp:
                    continue
                gc = g.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt))
                k = sum(passes(r) for r in gc.iter_rows(named=True))
                cells.append(f"{sym.removesuffix('USDT')} {mkt} {k}/{gc.height}")
                n_ok += k >= 2
            need = 3 if len(cells) == 4 else len(cells)
            by_feature[f"{hyp}:{feat}"] = (hyp, cells, n_ok >= need)
    rows = []
    for key, (hyp, cells, ok) in by_feature.items():
        feat = key.split(":", 1)[1]
        word = "supported" if ok else "not supported"
        rows.append([hyp, f"`{feat}`", ", ".join(cells), word if hyp == "H1" else f"**{word}**"])
    h1 = [ok for (hyp, _, ok) in by_feature.values() if hyp == "H1"]
    if h1:
        rows.append(["H1", "flow (any 2 of 4 windows)", f"{sum(h1)}/4 windows supported",
                     "**supported**" if sum(h1) >= 2 else "**not supported**"])
    return sorted(rows, key=lambda r: r[0])


def hypothesis_section(ic: pl.DataFrame) -> list[str]:
    return ["Cells list, per symbol x market, the horizons at which the 95% interval "
            "excludes zero with the registered sign.", "",
            md_table(["hypothesis", "feature", "horizons passing", "verdict"], hypothesis_rows(ic)),
            ""]


def ic_section(ic: pl.DataFrame, segment: str) -> list[str]:
    """Mean daily IC per model x horizon, one table per symbol x market. Bold = the 95%
    interval excludes zero (in either direction)."""
    out = []
    ic = ic.filter(pl.col("label") == "ret")
    hs = sorted(ic["horizon_s"].unique().to_list())
    for sym, mkt in figures.PANELS:
        g = ic.filter((pl.col("symbol") == sym) & (pl.col("market") == mkt))
        rows = []
        for model in figures.MODEL_STYLE:
            gm = g.filter(pl.col("model") == model)
            if gm.is_empty():
                continue
            cells = []
            for h in hs:
                r = gm.filter(pl.col("horizon_s") == h).row(0, named=True)
                s = _fmt(r["mean_ic"])
                cells.append(f"**{s}**" if r["ic_lo"] > 0 or r["ic_hi"] < 0 else s)
            rows.append([f"`{model}`", *cells])
        out += [f"**{sym} {mkt}** ({segment}, {g['n_days'].max()} test days)", "",
                md_table(["model", *[f"{h}s" for h in hs]], rows), ""]
    return out


def strategy_section(strat: pl.DataFrame, dsr: pl.DataFrame) -> list[str]:
    n = strat.height
    pos_g = strat.filter(pl.col("mean_gross_bps") > 0).height
    pos_n = strat.filter(pl.col("mean_net_bps") > 0).height
    top = strat.sort("sharpe_gross", descending=True, nulls_last=True).head(8)
    rows = [[r["symbol"], r["market"], f"{r['horizon_s']}s", f"{r['quantile']}",
             f"{r['trades_per_day']:.0f}", _fmt(r["gross_bps_per_trade"], 2),
             _fmt(2e4 * r["cost_rate"], 2, False), _fmt(r["mean_gross_bps"], 1),
             _fmt(r["mean_net_bps"], 1), _fmt(r["sharpe_gross"], 2), _fmt(r["sharpe_net"], 2)]
            for r in top.iter_rows(named=True)]
    out = [f"{n} variants tried (the whole pre-registered budget). "
           f"{pos_g} have positive mean daily P&L before costs; **{pos_n} after costs**.", "",
           "Top variants by gross daily Sharpe:", "",
           md_table(["symbol", "market", "hold", "quantile", "trades/day", "gross bps/trade",
                     "round-trip cost bps", "gross bps/day", "net bps/day", "SR gross", "SR net"],
                    rows), "", "Deflated Sharpe ratio of the best variant:", ""]
    rows = [[r["pnl"], f"{r['symbol']} {r['market']} {r['horizon_s']}s q={r['quantile']}",
             _fmt(r["sharpe_daily"], 3), _fmt(r["sharpe_annual"], 2), _fmt(r["sr0"], 3, False),
             str(r["n_trials"]), str(r["t_obs"]), _fmt(r["dsr"], 3, False)]
            for r in dsr.iter_rows(named=True)]
    out += [md_table(["P&L", "best variant", "SR (daily)", "SR (annualized)", "SR_0", "N", "T days",
                      "DSR"], rows), ""]
    return out


def spreads_section(sp: pl.DataFrame, study: Study) -> list[str]:
    rows = [[r["market"], r["symbol"], _fmt(r["half_spread_bps"], 4, False),
             _fmt(r["roll_bps"], 4, False), _fmt(r["tick_bps"], 4, False),
             _fmt(1e4 * study.taker_fee(r["market"]), 1, False)]
            for r in sp.iter_rows(named=True)]
    return [md_table(["market", "symbol", "half spread (bounce) bps", "Roll bps", "tick bps",
                      "taker fee bps"], rows), ""]


def holdout_section(ic: pl.DataFrame, strat: pl.DataFrame | None) -> list[str]:
    ic = ic.filter(pl.col("label") == "ret")
    rows = []
    for r in ic.sort("symbol", "market", "model", "horizon_s").iter_rows(named=True):
        rows.append([r["symbol"], r["market"], f"`{r['model']}`", f"{r['horizon_s']}s",
                     _fmt(r["mean_ic"]), f"[{_fmt(r['ic_lo'])}, {_fmt(r['ic_hi'])}]",
                     verdict(r, r["market"])])
    out = ["Primary metric: mean daily Spearman IC on the holdout days, block-bootstrap 95% "
           "interval; success = interval excludes zero with the registered sign.", "",
           md_table(["symbol", "market", "model", "horizon", "mean IC", "95% interval", "success"],
                    rows), ""]
    if strat is not None:
        r = strat.row(0, named=True)
        out += [f"Frozen best development variant ({r['symbol']} {r['market']} {r['horizon_s']}s, "
                f"q={r['quantile']}) on the holdout: {r['n_days']} days, "
                f"{r['trades_per_day']:.0f} trades/day, gross {_fmt(r['mean_gross_bps'], 1)} bps/day, "
                f"net {_fmt(r['mean_net_bps'], 1)} bps/day, net daily Sharpe "
                f"{_fmt(r['sharpe_net'], 2)}.", ""]
    return out


def data_section(act: pl.DataFrame, holdout_start: dt.date) -> list[str]:
    act = act.with_columns(pl.when(pl.col("date") < holdout_start).then(pl.lit("development"))
                           .otherwise(pl.lit("holdout")).alias("segment"))
    g = (act.group_by("segment", "symbol", "market", maintain_order=True)
         .agg(pl.len().alias("days"), pl.col("trades").sum(), pl.col("notional").sum(),
              pl.col("trades").median().alias("median_trades"),
              (pl.col("max_gap_s") > 60).sum().alias("gap_days"))
         .sort("segment", "symbol", pl.col("market").replace({"spot": "0", "futures": "1"})))
    rows = [[r["segment"], f"{r['symbol']} {r['market']}", str(r["days"]),
             f"{r['trades'] / 1e6:.1f} M", f"{r['median_trades'] / 1e6:.2f} M",
             f"${r['notional'] / 1e9:,.0f} bn", str(r["gap_days"])]
            for r in g.iter_rows(named=True)]
    return [md_table(["segment", "market", "days", "aggTrades", "median per day", "notional",
                      "days with a gap > 60 s"], rows), ""]


def lead_lag_section(ll: pl.DataFrame) -> list[str]:
    rows = []
    for (seg, sym), g in ll.group_by("segment", "symbol", maintain_order=True):
        c = dict(g.select("lag_s", "corr").iter_rows())
        lead = sum(v for k, v in c.items() if k > 0)
        lag = sum(v for k, v in c.items() if k < 0)
        rows.append([seg, sym, _fmt(c[0], 3, False), _fmt(c[1], 3), _fmt(c[-1], 3),
                     _fmt(lead, 3), _fmt(lag, 3)])
    return ["Correlation of the futures return in second t with the spot return in second "
            "t + k, averaged over days (stale seconds excluded). k > 0: futures move first.", "",
            md_table(["segment", "symbol", "k = 0", "k = +1", "k = −1", "Σ k = +1..+10",
                      "Σ k = −10..−1"], rows), ""]


def break_even_section(be: pl.DataFrame) -> list[str]:
    be = be.with_columns((pl.col("break_even_bps") / pl.col("cost_bps")).alias("share"))
    top = be.sort("share", descending=True).head(5)
    rows = [[f"{r['symbol']} {r['market']} {r['horizon_s']}s q={r['quantile']}",
             _fmt(r["break_even_bps"], 2), _fmt(r["cost_bps"], 2, False),
             f"{100 * r['share']:.0f}%"] for r in top.iter_rows(named=True)]
    head = ("Break-even one-way cost = total gross P&L / total traded notional: the cost per "
            "fill at which a variant would break even.")
    if be.height == 1:
        r = top.row(0, named=True)
        return [f"{head} Frozen variant: {_fmt(r['break_even_bps'], 2)} bps against an actual "
                f"{_fmt(r['cost_bps'], 2, False)} bps ({100 * r['share']:.0f}% covered).", ""]
    return [f"{head} {be.filter(pl.col('share') >= 1).height} of {be.height} variants reach "
            "their actual cost; the five closest:", "",
            md_table(["variant", "break-even bps", "actual one-way cost bps", "share covered"],
                     rows), ""]


def comparison_section(dev: pl.DataFrame, hold: pl.DataFrame) -> list[str]:
    d = {(r[0], r[1]): r for r in hypothesis_rows(dev)}
    rows = [[r[0], r[1], d.get((r[0], r[1]), ["", "", "n/a", "n/a"])[3], r[2], r[3]]
            for r in hypothesis_rows(hold)]
    return [md_table(["hypothesis", "feature", "development verdict", "holdout: horizons passing",
                      "holdout verdict"], rows), ""]


def _variant(daily: pl.DataFrame, r: dict) -> pl.DataFrame:
    return daily.filter((pl.col("symbol") == r["symbol"]) & (pl.col("market") == r["market"])
                        & (pl.col("horizon_s") == r["horizon_s"])
                        & (pl.col("quantile") == r["quantile"]))


def build(study: Study, results: Path) -> None:
    fig_dir = results / "figures"
    holdout_start = study.dev_days[-1] + dt.timedelta(days=1)
    md = ["# Results summary", "",
          "Generated by `make report` from the CSVs in this folder; do not edit by hand. "
          "Contains data from Binance Vision, CC BY-NC-SA 4.0.", ""]
    if (results / "daily_activity.csv").exists():
        act = pl.read_csv(results / "daily_activity.csv", try_parse_dates=True)
        figures.daily_activity(act, holdout_start, fig_dir / "data_daily_activity.png")
        md += ["## Data", "", *data_section(act, holdout_start)]
    if (results / "half_spreads.csv").exists():
        md += ["## Cost model (development days)", "",
               *spreads_section(pl.read_csv(results / "half_spreads.csv"), study)]
    if (results / "dev_ic.csv").exists():
        ic = pl.read_csv(results / "dev_ic.csv")
        figures.ic_by_horizon(ic, fig_dir / "dev_ic_by_horizon.png",
                              title="Signal decay on development days: mean daily IC by horizon")
        figures.skip_label_check(ic, fig_dir / "dev_ic_skip_label.png")
        figures.hypothesis_forest(ic, verdict, fig_dir / "dev_hypotheses.png",
                                  "Pre-registered hypotheses on development days")
        md += ["## Hypotheses on development days", "",
               "The pre-registered success rule applied to development days. Informative only: "
               "the confirmatory test is the holdout.", "", *hypothesis_section(ic)]
        md += ["## Information coefficients (development days)", "",
               "Mean daily Spearman IC of walk-forward predictions. **Bold**: the block-bootstrap "
               "95% interval excludes zero.", "", *ic_section(ic, "dev")]
    if (results / "dev_daily_ic.csv").exists():
        daily = pl.read_csv(results / "dev_daily_ic.csv", try_parse_dates=True)
        if (results / "holdout_daily_ic.csv").exists():
            daily = pl.concat([daily, pl.read_csv(results / "holdout_daily_ic.csv",
                                                  try_parse_dates=True)])
        figures.ic_timeline(daily, holdout_start, fig_dir / "ic_timeline.png")
    if (results / "dev_ic_by_vol.csv").exists():
        figures.ic_by_vol(pl.read_csv(results / "dev_ic_by_vol.csv"), fig_dir / "dev_ic_by_vol.png")
    if (results / "lead_lag.csv").exists():
        ll = pl.read_csv(results / "lead_lag.csv")
        figures.lead_lag(ll, fig_dir / "lead_lag.png")
        md += ["## Lead-lag of futures and spot returns", "", *lead_lag_section(ll)]
    if (results / "dev_strategy.csv").exists():
        strat, dsr = pl.read_csv(results / "dev_strategy.csv"), pl.read_csv(results / "dev_dsr.csv")
        daily = pl.read_csv(results / "dev_strategy_daily.csv", try_parse_dates=True)
        figures.edge_vs_cost(strat, fig_dir / "dev_edge_vs_cost.png",
                             max(study["search"]["threshold_quantiles"]))
        figures.sharpe_deflation(dsr, fig_dir / "dev_sharpe_deflation.png")
        b = dsr.filter(pl.col("pnl") == "gross").row(0, named=True)
        figures.cumulative_pnl(_variant(daily, b), fig_dir / "dev_best_variant_pnl.png",
                               f"Best gross variant: {b['symbol']} {b['market']}, hold "
                               f"{b['horizon_s']}s, q={b['quantile']}")
        md += ["## Strategy search (development days)", "", *strategy_section(strat, dsr)]
        if (results / "dev_break_even.csv").exists():
            be = pl.read_csv(results / "dev_break_even.csv")
            figures.break_even_heatmap(be, fig_dir / "dev_break_even.png")
            md += break_even_section(be)
    if (results / "holdout_ic.csv").exists():
        ic = pl.read_csv(results / "holdout_ic.csv")
        hs = results / "holdout_strategy.csv"
        figures.ic_by_horizon(ic, fig_dir / "holdout_ic_by_horizon.png",
                              title="Holdout: mean daily IC by horizon")
        figures.hypothesis_forest(ic, verdict, fig_dir / "holdout_hypotheses.png",
                                  "Pre-registered hypotheses on the holdout (confirmatory test)")
        daily = pl.read_csv(results / "holdout_daily_ic.csv", try_parse_dates=True)
        sel = dict(symbol="BTCUSDT", market="futures", horizon_s=30, model="ridge:all", label="ret")
        flt = [pl.col(k) == v for k, v in sel.items()]
        figures.ic_by_day(daily.filter(*flt), ic.filter(*flt), fig_dir / "holdout_ic_by_day.png",
                          "Holdout daily IC: ridge, BTC futures, 30 s")
        md += ["## Holdout (opened once, after prereg-v1)", "", "### Hypotheses", "",
               *hypothesis_section(ic)]
        if (results / "dev_ic.csv").exists():
            dev = pl.read_csv(results / "dev_ic.csv")
            figures.dev_vs_holdout(dev, ic, fig_dir / "dev_vs_holdout_ic.png")
            md += ["### Development vs holdout verdicts", "", *comparison_section(dev, ic)]
        strat = pl.read_csv(hs) if hs.exists() else None
        if strat is not None:
            r = strat.row(0, named=True)
            sd = pl.read_csv(results / "holdout_strategy_daily.csv", try_parse_dates=True)
            figures.cumulative_pnl(_variant(sd, r), fig_dir / "holdout_frozen_variant_pnl.png",
                                   f"Holdout, frozen variant: {r['symbol']} {r['market']}, hold "
                                   f"{r['horizon_s']}s, q={r['quantile']}")
        md += ["### All cells", "", *holdout_section(ic, strat)]
        if (results / "holdout_break_even.csv").exists():
            md += break_even_section(pl.read_csv(results / "holdout_break_even.csv"))
    (results / "summary.md").write_text("\n".join(md))
    log.info("wrote %s and %s", results / "summary.md", fig_dir)
