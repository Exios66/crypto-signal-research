"""Cost-aware strategy search over the pre-declared variant grid, and its deflation.

A variant = model x horizon x threshold quantile x market x symbol (grid in
``configs/study.toml`` [search.grid]). For each walk-forward test day k:

* threshold = quantile ``q`` of |prediction| over the out-of-sample predictions of
  **earlier** test days only (the first test day has no history and is not traded);
* hold the sign of the prediction for ``h`` bars when |prediction| > threshold
  (:func:`csr.backtest.hold_signal`), flat at the end of each day;
* P&L per day gross, net of taker fee + half spread, and net with costs doubled.

Every variant is appended to ``results/runs.csv`` (the budget is enforced there).
The best variant by net daily Sharpe is then deflated with the number of variants
tried and the variance of their Sharpes.
"""

from __future__ import annotations

import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from csr import runs
from csr.backtest import hold_signal, run_backtest
from csr.config import Study
from csr.dsr import deflated_sharpe_from_returns
from csr.evaluate import pred_path

log = logging.getLogger("csr.search")


@dataclass(frozen=True)
class Variant:
    model: str
    horizon_s: int
    quantile: float
    market: str
    symbol: str

    @property
    def key(self) -> str:
        return runs.variant_key(self.model, "-", self.horizon_s, self.quantile, self.market,
                                self.symbol)

    def as_dict(self) -> dict:
        return {"model": self.model, "horizon_s": self.horizon_s, "quantile": self.quantile,
                "market": self.market, "symbol": self.symbol}


def variant_grid(study: Study) -> list[Variant]:
    g = study["search"]["grid"]
    return [Variant(m, h, q, mk, s) for m, h, q, mk, s in itertools.product(
        g["models"], g["horizons_s"], g["quantiles"], study["data"]["markets"],
        study["data"]["symbols"])]


def cost_rate(study: Study, market: str, symbol: str) -> float:
    return study.taker_fee(market) + study.half_spread(market, symbol)


def daily_pnl(preds: pl.DataFrame, model: str, h: int, q: float, rate: float,
              history: np.ndarray | None = None) -> pl.DataFrame:
    """Per test day: gross, net and net-at-2x-cost return on 1 unit of notional.

    ``history`` holds |prediction| from earlier out-of-sample days (e.g. development
    days when trading the holdout); it seeds the threshold of the first day.
    """
    past = [] if history is None or history.size == 0 else [history]
    rows = []
    for (d,), day in preds.sort("ts").group_by("date", maintain_order=True):
        p = day[model].to_numpy().astype(float)
        a = np.abs(p[np.isfinite(p)])
        if past:
            thr = float(np.quantile(np.concatenate(past), q))
            price = day["last"].to_numpy().astype(float)
            target = hold_signal(p, h, thr)
            gross = run_backtest(price, target, 0.0)
            net = run_backtest(price, target, rate)
            net2 = run_backtest(price, target, 2 * rate)
            rows.append({"date": d, "threshold": thr, "gross": gross.equity[-1],
                         "net": net.equity[-1], "net_2x": net2.equity[-1],
                         "turnover": net.traded_notional.sum(),
                         "n_entries": int(np.sum((target != 0)
                                                 & (np.diff(target, prepend=0) != 0)))})
        if a.size:
            past.append(a)
    return pl.DataFrame(rows)


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    sd = x.std(ddof=1) if x.size > 1 else 0.0
    return float(x.mean() / sd) if sd > 0 else float("nan")


def summarize(v: Variant, daily: pl.DataFrame) -> dict:
    out = v.as_dict() | {"variant": v.key, "n_days": daily.height}
    for c in ("gross", "net", "net_2x"):
        x = daily[c].to_numpy() if daily.height else np.array([])
        out[f"mean_{c}"] = float(x.mean()) if x.size else float("nan")
        out[f"sharpe_{c}"] = sharpe(x)
    out["turnover_per_day"] = float(daily["turnover"].mean()) if daily.height else float("nan")
    return out


def run(study: Study, segment: str, results: Path) -> pl.DataFrame:
    """Development search: every variant in the grid, logged, then the DSR of the best."""
    if segment != "dev":
        raise ValueError("the search runs on development days only; use run_frozen for the holdout")
    budget = study["search"]["variant_budget"]
    runs_csv = results / "runs.csv"
    summaries, dailies = [], []
    cache: dict[tuple, pl.DataFrame] = {}
    for v in variant_grid(study):
        key = (v.symbol, v.market, v.horizon_s)
        if key not in cache:
            cache.clear()
            cache[key] = pl.read_parquet(pred_path("dev", v.symbol, v.market, v.horizon_s))
        daily = daily_pnl(cache[key], v.model, v.horizon_s, v.quantile,
                          cost_rate(study, v.market, v.symbol))
        s = summarize(v, daily)
        runs.log_run({"segment": segment, "variant": v.key, "model": v.model, "feature": "-",
                      "horizon_s": v.horizon_s, "threshold": v.quantile, "market": v.market,
                      "symbol": v.symbol, "sharpe_daily": s["sharpe_net"],
                      "n_days": s["n_days"]}, runs_csv, budget=budget)
        summaries.append(s)
        dailies.append(daily.with_columns(pl.lit(v.key).alias("variant")))
        log.info("%-48s Sharpe gross %+.3f net %+.3f net2x %+.3f", v.key, s["sharpe_gross"],
                 s["sharpe_net"], s["sharpe_net_2x"])
    summary = pl.DataFrame(summaries)
    daily_all = pl.concat(dailies, how="vertical")
    results.mkdir(parents=True, exist_ok=True)
    summary.write_csv(results / f"{segment}_search.csv")
    daily_all.write_csv(results / f"{segment}_search_daily.csv")
    write_dsr(summary, daily_all, runs_csv, results / f"{segment}_dsr.json")
    return summary


def write_dsr(summary: pl.DataFrame, daily: pl.DataFrame, runs_csv: Path, out: Path) -> dict:
    ok = summary.filter(pl.col("sharpe_net").is_not_nan())
    best = ok.sort("sharpe_net", descending=True).row(0, named=True)
    r = daily.filter(pl.col("variant") == best["variant"])["net"].to_numpy()
    n = runs.n_variants(runs_csv)
    v = runs.sharpe_variance(runs_csv)
    d = deflated_sharpe_from_returns(r, n, v)
    res = {"best_variant": best["variant"], "best": {k: best[k] for k in
           ("model", "horizon_s", "quantile", "market", "symbol")},
           "n_variants": n, "var_sharpes": v, **d}
    out.write_text(json.dumps(res, indent=2, default=float))
    log.info("best %s: SR %.3f, SR0 %.3f, DSR %.3f (N=%d)", best["variant"], d["sr"], d["sr0"],
             d["dsr"], n)
    return res


def run_frozen(study: Study, results: Path) -> dict:
    """Holdout: trade only the frozen best development variant, once."""
    from csr.config import assert_holdout_unlocked

    assert_holdout_unlocked(study.raw["window"])
    frozen = json.loads((results / "dev_dsr.json").read_text())["best"]
    v = Variant(frozen["model"], frozen["horizon_s"], frozen["quantile"], frozen["market"],
                frozen["symbol"])
    dev = pl.read_parquet(pred_path("dev", v.symbol, v.market, v.horizon_s))
    hist = np.abs(dev[v.model].drop_nulls().drop_nans().to_numpy())
    hold = pl.read_parquet(pred_path("holdout", v.symbol, v.market, v.horizon_s))
    daily = daily_pnl(hold, v.model, v.horizon_s, v.quantile, cost_rate(study, v.market, v.symbol),
                      history=hist)
    s = summarize(v, daily)
    daily.write_csv(results / "holdout_search_daily.csv")
    (results / "holdout_strategy.json").write_text(json.dumps(s, indent=2, default=float))
    return s
