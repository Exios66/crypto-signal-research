"""Figures and ``results/summary.md``: every number in the write-up, regenerated from results/.

Nothing here computes a statistic; it only formats the CSVs written by the
``eval``, ``search`` and ``holdout`` steps, so the report cannot drift from them.
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from csr import figures
from csr.config import Study
from csr.features import registered_sign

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


def build(study: Study, results: Path) -> None:
    fig_dir = results / "figures"
    md = ["# Results summary", "",
          "Generated by `make report` from the CSVs in this folder; do not edit by hand. "
          "Contains data from Binance Vision, CC BY-NC-SA 4.0.", ""]
    if (results / "half_spreads.csv").exists():
        md += ["## Cost model (development days)", "",
               *spreads_section(pl.read_csv(results / "half_spreads.csv"), study)]
    if (results / "dev_ic.csv").exists():
        ic = pl.read_csv(results / "dev_ic.csv")
        figures.ic_by_horizon(ic, fig_dir / "dev_ic_by_horizon.png",
                              title="Signal decay on development days: mean daily IC by horizon")
        figures.skip_label_check(ic, fig_dir / "dev_ic_skip_label.png")
        md += ["## Information coefficients (development days)", "",
               "Mean daily Spearman IC of walk-forward predictions. **Bold**: the block-bootstrap "
               "95% interval excludes zero.", "", *ic_section(ic, "dev")]
    if (results / "dev_ic_by_vol.csv").exists():
        figures.ic_by_vol(pl.read_csv(results / "dev_ic_by_vol.csv"), fig_dir / "dev_ic_by_vol.png")
    if (results / "dev_strategy.csv").exists():
        strat, dsr = pl.read_csv(results / "dev_strategy.csv"), pl.read_csv(results / "dev_dsr.csv")
        daily = pl.read_csv(results / "dev_strategy_daily.csv", try_parse_dates=True)
        figures.edge_vs_cost(strat, fig_dir / "dev_edge_vs_cost.png",
                             max(study["search"]["threshold_quantiles"]))
        figures.sharpe_deflation(dsr, fig_dir / "dev_sharpe_deflation.png")
        b = dsr.filter(pl.col("pnl") == "gross").row(0, named=True)
        best = daily.filter((pl.col("symbol") == b["symbol"]) & (pl.col("market") == b["market"])
                            & (pl.col("horizon_s") == b["horizon_s"])
                            & (pl.col("quantile") == b["quantile"]))
        figures.cumulative_pnl(best, fig_dir / "dev_best_variant_pnl.png",
                               f"Best gross variant: {b['symbol']} {b['market']}, hold "
                               f"{b['horizon_s']}s, q={b['quantile']}")
        md += ["## Strategy search (development days)", "", *strategy_section(strat, dsr)]
    if (results / "holdout_ic.csv").exists():
        ic = pl.read_csv(results / "holdout_ic.csv")
        hs = results / "holdout_strategy.csv"
        figures.ic_by_horizon(ic, fig_dir / "holdout_ic_by_horizon.png",
                              title="Holdout: mean daily IC by horizon")
        daily = pl.read_csv(results / "holdout_daily_ic.csv", try_parse_dates=True)
        sel = dict(symbol="BTCUSDT", market="futures", horizon_s=30, model="ridge:all", label="ret")
        flt = [pl.col(k) == v for k, v in sel.items()]
        figures.ic_by_day(daily.filter(*flt), ic.filter(*flt), fig_dir / "holdout_ic_by_day.png",
                          "Holdout daily IC: ridge, BTC futures, 30 s")
        md += ["## Holdout (opened once, after prereg-v1)", "",
               *holdout_section(ic, pl.read_csv(hs) if hs.exists() else None)]
    (results / "summary.md").write_text("\n".join(md))
    log.info("wrote %s and %s", results / "summary.md", fig_dir)
