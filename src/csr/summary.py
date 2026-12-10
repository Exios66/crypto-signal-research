"""Markdown summary of the result tables (results/SUMMARY.md), for README and site.

Development-day numbers are labelled as such: they are where settings were chosen,
not the pre-registered test, which is the holdout.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl

CREDIT = "Contains data from Binance Vision, CC BY-NC-SA 4.0."


def _ic_cell(mean: float, lo: float, hi: float) -> str:
    if mean is None or math.isnan(mean):
        return "n/a"
    star = "**" if (lo > 0 or hi < 0) else ""
    return f"{star}{mean:+.3f}{star} [{lo:+.3f}, {hi:+.3f}]"


def _table(df: pl.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * df.width]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.iter_rows()]
    return "\n".join(lines)


def ic_table(ic: pl.DataFrame, models: list[str]) -> str:
    """Rows: model x symbol x market; columns: horizons with IC [95% interval]."""
    d = ic.filter(pl.col("model").is_in(models)).with_columns(
        pl.struct("mean_ic", "ic_lo", "ic_hi").map_elements(
            lambda r: _ic_cell(r["mean_ic"], r["ic_lo"], r["ic_hi"]), return_dtype=pl.Utf8
        ).alias("cell"))
    wide = d.pivot(on="horizon_s", index=["model", "symbol", "market"], values="cell",
                   sort_columns=True)
    wide = wide.rename({c: f"{c} s" for c in wide.columns if c.isdigit()})
    order = {m: i for i, m in enumerate(models)}
    wide = wide.with_columns(pl.col("model").replace_strict(order, return_dtype=pl.Int64)
                             .alias("_o")).sort("_o", "symbol", "market").drop("_o")
    return _table(wide)


def write(results: Path, segment: str = "dev") -> Path:
    out = results / ("SUMMARY.md" if segment == "dev" else f"{segment.upper()}_SUMMARY.md")
    parts = [f"# Results summary ({'development days' if segment == 'dev' else segment})", ""]
    if segment == "dev":
        parts += ["> Development days 1-40 only: where models and thresholds were chosen. These",
                  "> are **not** the pre-registered test; that is the holdout (days 41-60).", ""]
    ic_path = results / f"{segment}_ic.csv"
    if ic_path.exists():
        ic = pl.read_csv(ic_path)
        n_days = int(ic["n_days"].max())
        sign = [m for m in ic["model"].unique().sort().to_list() if m.startswith("sign:")]
        parts += ["## Pre-registered sign models (H1-H3)", "",
                  f"Mean daily Spearman IC of `expected sign x feature` over {n_days} walk-forward "
                  "test days, with the 95% block-bootstrap interval. Positive = the expected "
                  "direction. **Bold**: interval excludes zero.", "",
                  ic_table(ic, sorted(sign, key=lambda m: (not m.startswith("sign:flow"), m))), "",
                  "## Ridge on all features", "", ic_table(ic, ["ridge:all"]), ""]
        ols = [m for m in ic["model"].unique().sort().to_list() if m.startswith("ols:")]
        parts += ["## One-variable OLS (exploratory: sign learned from data)", "",
                  ic_table(ic, ols), ""]
    srch = results / f"{segment}_search.csv"
    if srch.exists():
        s = pl.read_csv(srch).sort("sharpe_net", descending=True, nulls_last=True)
        n = s.height
        pos_gross = s.filter(pl.col("mean_gross") > 0).height
        pos_net = s.filter(pl.col("mean_net") > 0).height
        top = s.head(8).select(
            "model", "symbol", "market", "horizon_s", "quantile",
            pl.col("mean_gross").mul(1e4).round(2).alias("gross bps/day"),
            pl.col("mean_net").mul(1e4).round(2).alias("net bps/day"),
            pl.col("mean_net_2x").mul(1e4).round(2).alias("net 2x cost bps/day"),
            pl.col("sharpe_net").round(3).alias("daily Sharpe net"),
            pl.col("turnover_per_day").round(1).alias("turnover/day"))
        parts += ["## Strategy search (costs: taker fee + half spread)", "",
                  f"{n} variants. Gross P&L positive in {pos_gross}, net positive in {pos_net}. "
                  "P&L per day on 1 unit of notional; turnover = notional traded per day in "
                  "units of the position.", "", "Top variants by net daily Sharpe:", "",
                  _table(top), ""]
    dsr_path = results / f"{segment}_dsr.json"
    if dsr_path.exists():
        d = json.loads(dsr_path.read_text())
        parts += ["## Deflated Sharpe of the best variant", "",
                  f"Best: `{d['best_variant']}`. Daily Sharpe {d['sr']:.3f} over {d['t_obs']} days; "
                  f"expected maximum of {d['n_variants']} null variants SR0 = {d['sr0']:.3f}; "
                  f"skew {d['skew']:.2f}, kurtosis {d['kurt']:.2f}; **DSR = {d['dsr']:.3f}**.", "",
                  f"SR0 scales with the spread of Sharpe ratios across the variants tried "
                  f"(variance {d['var_sharpes']:.2f} here): variants that trade often and lose "
                  "their edge to costs have large negative Sharpes, which widens that spread. "
                  "The best variant's Sharpe is negative, so the conclusion does not hinge on SR0.",
                  ""]
    bounce = results / "robustness_bounce.csv"
    if bounce.exists() and segment == "dev":
        b = pl.read_csv(bounce).filter(pl.col("horizon_s") <= 5).sort(
            "symbol", "market", "horizon_s", "model").select(
            "model", "symbol", "market", "horizon_s",
            pl.col("mean_ic").round(4).alias("IC"),
            pl.col("mean_ic_skip1").round(4).alias("IC skip-one-bar"),
            pl.col("ic_skip1_lo").round(4).alias("skip lo"),
            pl.col("ic_skip1_hi").round(4).alias("skip hi"))
        parts += ["## Bid-ask bounce check", "",
                  "Sign-model IC on the standard label and on the label that starts one bar "
                  "later (after the trade that set the feature). Horizons up to 5 s, where the "
                  "bounce matters; every horizon is in `results/robustness_bounce.csv`.", "",
                  _table(b), ""]
    terc = results / "robustness_vol_tercile.csv"
    if terc.exists() and segment == "dev":
        tv = pl.read_csv(terc)
        hz = 60 if 60 in tv["horizon_s"].to_list() else int(tv["horizon_s"].max())
        t = (tv.filter(pl.col("horizon_s") == hz)
             .pivot(on="vol_tercile", index=["model", "symbol", "market"], values="mean_ic"))
        cols = [c for c in ("low", "mid", "high") if c in t.columns]
        t = t.select("model", "symbol", "market", *[pl.col(c).round(4) for c in cols]).sort(
            "model", "symbol", "market")
        parts += [f"## By volatility tercile ({hz} s horizon, mean daily IC)", "", _table(t), ""]
    hs = results / "half_spread.csv"
    if hs.exists():
        h = pl.read_csv(hs).select("symbol", "market",
                                   pl.col("half_spread_bps_median").round(5).alias("half spread bps"))
        parts += ["## Measured half spreads (development days)", "", _table(h), ""]
    parts += ["---", "", CREDIT, ""]
    out.write_text("\n".join(parts))
    return out
