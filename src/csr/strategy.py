"""Pre-registered strategy search, cost-aware P&L and the deflated Sharpe ratio.

Grid (``[search]`` in configs/study.toml): one model (ridge on all features) x every
horizon x three entry thresholds x market x symbol = 60 variants, the whole budget.

Rule for a variant (h, q): on test day k, the threshold is the q-quantile of
|prediction| over all *earlier* out-of-sample days (never the training set, never
the same day); the first test day has no history and is not traded. When flat and
|prediction| > threshold on a bar that is not stale, take the sign and hold for h
bars, then re-check. Each day is traded on its own and closed at the end of the day.

Every variant is scored three ways: gross, net of the pre-registered cost (taker fee
+ measured half spread, paid on entry and exit), and net of twice that cost. Each
is logged to ``results/runs.csv``; the best net Sharpe is deflated with N = the
number of distinct variants tried and V = the variance of their Sharpes.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import polars as pl

from csr import runs
from csr.backtest import hold_signal, run_backtest
from csr.config import Study
from csr.dsr import deflated_sharpe_from_returns
from csr.evaluate import pred_path

log = logging.getLogger("csr.strategy")
SQRT_YEAR = math.sqrt(365.0)


def cost_rate(study: Study, market: str, symbol: str) -> float:
    """Pre-registered one-way cost as a fraction of traded notional."""
    return study.taker_fee(market) + study.half_spread(market, symbol)


def day_thresholds(abs_pred_by_day: list[np.ndarray], q: float,
                   history: list[np.ndarray] | None = None) -> list[float]:
    """Threshold for each day = q-quantile of |pred| over earlier days (plus ``history``).

    NaN for a day with no earlier out-of-sample predictions.
    """
    past = [a[np.isfinite(a)] for a in (history or [])]
    out = []
    for a in abs_pred_by_day:
        pool = np.concatenate(past) if past else np.empty(0)
        out.append(float(np.quantile(pool, q)) if pool.size else float("nan"))
        past.append(a[np.isfinite(a)])
    return out


def simulate_day(pred: np.ndarray, price: np.ndarray, stale: np.ndarray, horizon: int,
                 threshold: float, cost: float) -> dict[str, float]:
    """One day of the hold-h rule: gross / net / 2x-cost returns per unit notional."""
    target = hold_signal(pred, horizon, threshold, can_enter=~stale)
    gross = run_backtest(price, target, 0.0)
    net = run_backtest(price, target, cost)
    net2 = run_backtest(price, target, 2 * cost)
    entries = int(np.sum((target != 0) & (np.diff(target, prepend=np.int8(0)) != 0)))
    return {"gross": float(gross.equity[-1]), "net": float(net.equity[-1]),
            "net_2x": float(net2.equity[-1]), "n_trades": entries,
            "turnover": float(gross.traded_notional.sum()), "bars_in_market": int(np.sum(target != 0))}


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else float("nan")


def _split_days(preds: pl.DataFrame, model: str):
    out = []
    for (d,), g in preds.sort("ts").group_by("date", maintain_order=True):
        out.append((d, g[model].to_numpy(), g["last"].to_numpy(), g["stale"].to_numpy()))
    return out


def run_variant_grid(study: Study, segment: str, symbol: str, market: str, h: int,
                     quantiles: list[float], history: pl.DataFrame | None = None) -> list[dict]:
    """Daily results of every threshold for one symbol x market x horizon."""
    model = study["search"]["model"]
    preds = pl.read_parquet(pred_path(segment, symbol, market, h))
    days = _split_days(preds, model)
    hist = None if history is None else [p for _, p, _, _ in _split_days(history, model)]
    cost = cost_rate(study, market, symbol)
    rows = []
    for q in quantiles:
        thr = day_thresholds([np.abs(p) for _, p, _, _ in days], q,
                             None if hist is None else [np.abs(p) for p in hist])
        for (d, p, px, st), t in zip(days, thr, strict=True):
            if not math.isfinite(t):
                continue
            r = simulate_day(p, px, st, h, t, cost)
            rows.append({"segment": segment, "symbol": symbol, "market": market, "horizon_s": h,
                         "quantile": q, "date": d, "threshold": t, "cost_rate": cost, **r})
    return rows


def summarize(daily: pl.DataFrame) -> pl.DataFrame:
    keys = ["segment", "symbol", "market", "horizon_s", "quantile"]
    out = []
    for k, g in daily.group_by(keys, maintain_order=True):
        rec = dict(zip(keys, k, strict=True))
        trades = int(g["n_trades"].sum())
        rec.update({
            "n_days": g.height,
            "cost_rate": g["cost_rate"][0],
            "trades_per_day": trades / g.height,
            "gross_bps_per_trade": 1e4 * g["gross"].sum() / trades if trades else float("nan"),
            "mean_gross_bps": 1e4 * g["gross"].mean(),
            "mean_net_bps": 1e4 * g["net"].mean(),
            "mean_net_2x_bps": 1e4 * g["net_2x"].mean(),
            "sharpe_gross": sharpe(g["gross"].to_numpy()),
            "sharpe_net": sharpe(g["net"].to_numpy()),
            "sharpe_net_2x": sharpe(g["net_2x"].to_numpy()),
            "turnover_per_day": g["turnover"].mean(),
        })
        out.append(rec)
    return pl.DataFrame(out)


def variant_name(study: Study, r: dict) -> str:
    return runs.variant_key(study["search"]["model"], "all", r["horizon_s"], r["quantile"],
                            r["market"], r["symbol"])


def deflate(summary: pl.DataFrame, daily: pl.DataFrame, column: str, n_trials: int) -> dict:
    """DSR of the variant with the best ``sharpe_<column>``, deflated over all variants."""
    best = summary.sort(f"sharpe_{column}", descending=True, nulls_last=True).row(0, named=True)
    sharpes = summary[f"sharpe_{column}"].drop_nans().drop_nulls().to_numpy()
    r = daily.filter(
        (pl.col("symbol") == best["symbol"]) & (pl.col("market") == best["market"])
        & (pl.col("horizon_s") == best["horizon_s"]) & (pl.col("quantile") == best["quantile"])
    ).sort("date")[column].to_numpy()
    var = float(np.var(sharpes, ddof=1)) if sharpes.size > 1 else float("nan")
    if np.isfinite(r).sum() > 2:
        d = deflated_sharpe_from_returns(r, n_trials, var)
    else:  # too few days for a Sharpe, let alone its deflation
        d = dict.fromkeys(["sr", "sr0", "skew", "kurt", "dsr"], float("nan")) | {"t_obs": r.size}
    return {"pnl": column, "symbol": best["symbol"], "market": best["market"],
            "horizon_s": best["horizon_s"], "quantile": best["quantile"], "n_trials": n_trials,
            "var_sharpes": var, "sharpe_daily": d["sr"],
            "sharpe_annual": d["sr"] * SQRT_YEAR, "sr0": d["sr0"], "t_obs": d["t_obs"],
            "skew": d["skew"], "kurt": d["kurt"], "dsr": d["dsr"]}


def search(study: Study, results: Path) -> pl.DataFrame:
    """The development-day search over the full pre-registered grid; every variant is
    appended to ``results/runs.csv``."""
    cfg = study["search"]
    runs_csv = results / runs.RUNS_CSV.name
    daily = []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            for h in study.horizons:
                daily += run_variant_grid(study, "dev", sym, mkt, h, cfg["threshold_quantiles"])
    daily_df = pl.DataFrame(daily)
    summary = summarize(daily_df)
    for r in summary.iter_rows(named=True):
        runs.log_run({"segment": "dev", "variant": variant_name(study, r), "model": cfg["model"],
                      "feature": "all", "horizon_s": r["horizon_s"], "threshold": r["quantile"],
                      "market": r["market"], "symbol": r["symbol"], "n_days": r["n_days"],
                      "sharpe_daily": r["sharpe_net"], "sharpe_daily_gross": r["sharpe_gross"]},
                     runs_csv, budget=cfg["variant_budget"])
    n = runs.n_variants(runs_csv)
    dsr = pl.DataFrame([deflate(summary, daily_df, c, n) for c in ("gross", "net")])
    results.mkdir(parents=True, exist_ok=True)
    daily_df.write_csv(results / "dev_strategy_daily.csv", float_precision=8)
    summary.write_csv(results / "dev_strategy.csv", float_precision=6)
    dsr.write_csv(results / "dev_dsr.csv", float_precision=6)
    for r in dsr.iter_rows(named=True):
        log.info("best %s: %s %s %ss q=%s daily SR=%.3f SR0=%.3f DSR=%.3f", r["pnl"], r["symbol"],
                 r["market"], r["horizon_s"], r["quantile"], r["sharpe_daily"], r["sr0"], r["dsr"])
    return summary


def holdout(study: Study, results: Path) -> pl.DataFrame:
    """The frozen best development variant (by net Sharpe), run once on the holdout."""
    best = pl.read_csv(results / "dev_dsr.csv").filter(pl.col("pnl") == "net").row(0, named=True)
    sym, mkt, h, q = best["symbol"], best["market"], best["horizon_s"], best["quantile"]
    history = pl.read_parquet(pred_path("dev", sym, mkt, h))
    daily = pl.DataFrame(run_variant_grid(study, "holdout", sym, mkt, h, [q], history))
    daily.write_csv(results / "holdout_strategy_daily.csv", float_precision=8)
    summary = summarize(daily)
    summary.write_csv(results / "holdout_strategy.csv", float_precision=6)
    return summary
