"""Phase 2: the pre-registered execution-aware strategy search (PREREGISTRATION_PHASE2.md).

Steps, each writing to ``results/phase2/``:

* :func:`build_inputs` - per-second quote proxies (:mod:`csr.quotes`) and the activity
  filter for one segment, from trades; written next to the feature tables.
* :func:`run_grid` - every variant of the grid on one segment's days, priced at the
  primary fees and every pre-registered sensitivity. The phase-1 walk-forward ridge
  predictions drive it unchanged.
* :func:`search` - development days: all 144 variants, logged against the budget in
  ``phase2_runs.csv``; selection (highest daily net Sharpe at VIP 0 fees among variants
  with at least ``min_trades`` trades) and its deflated Sharpe for N = 144 and N = 204.
* :func:`holdout` / :func:`forward` - the paired test of the selected variant against the
  phase-1 baseline: mean daily net difference with a day-bootstrap interval, and the
  break-even cover condition.

The selection reads development rows only; the holdout and forward steps only read the
selection that the development step wrote.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from csr import bars as bars_mod
from csr import runs
from csr.config import (
    Study,
    assert_forward_unlocked,
    assert_holdout_unlocked,
    assert_phase2_frozen,
    forward_days,
    is_forward_day,
)
from csr.data import load_trades
from csr.dsr import deflated_sharpe_from_returns
from csr.evaluate import pred_path
from csr.execution import DayBook, Fees, Rule, price_day, simulate_day
from csr.quotes import last_quotes, quote_proxies
from csr.strategy import SQRT_YEAR, day_thresholds, sharpe
from qdata.paths import derived_root

log = logging.getLogger("csr.phase2")
MARKET = "futures"
VARIANT_KEYS = ["symbol", "horizon_s", "quantile", "execution", "exit", "filter"]
WARMUP_DAYS = 2   # trades read before a segment's first day: quote carry and the activity median


class SelectionFrozen(RuntimeError):
    """The development selection cannot be redone once the holdout test has been run."""


def guard(study: Study | None, *segments: str) -> None:
    """Every phase-2 step: prereg-v2 must exist (§8.1), the study's signal sections must be
    the prereg-v1 ones (§8.14), plus the lock of each segment read."""
    assert_phase2_frozen(study)
    if any(s != "dev" for s in segments):
        assert_holdout_unlocked()
    if "forward" in segments:
        assert_forward_unlocked()


# ---------------------------------------------------------------- inputs

def inputs_path(segment: str, symbol: str, root: Path | None = None) -> Path:
    return (root or derived_root()) / "phase2_inputs" / f"segment={segment}" \
        / f"symbol={symbol}" / f"market={MARKET}" / "part-0.parquet"


def segment_days(study: Study, p2: dict, segment: str) -> list[dt.date]:
    if segment == "dev":
        return study.dev_days
    if segment == "holdout":
        return study.holdout_days
    if segment == "forward":
        return forward_days(p2)
    raise ValueError(f"unknown segment {segment}")


def build_inputs(study: Study, p2: dict, segment: str, days: list[dt.date]) -> None:
    """Quote proxies, trades in the last ``activity_window_s`` seconds and the calm flag.

    ``calm_limit`` on day d is the median over day d-1 of that rolling count; the first
    built day has no limit and never counts as calm. Up to WARMUP_DAYS earlier days are
    read first (never before the study window), then dropped.
    """
    guard(study, segment)
    window = p2["filter"]["activity_window_s"]
    first = study.days[0]
    warm = [days[0] - dt.timedelta(days=k) for k in range(WARMUP_DAYS, 0, -1)]
    warm = [d for d in warm if d >= first]
    for sym in p2["grid"]["symbols"]:
        parts = []
        bid = ask = prev_ts = prev_px = None
        for d in warm + days:
            trades = load_trades(MARKET, sym, [d], study)
            start = dt.datetime.combine(d, dt.time(), dt.UTC)
            end = start + dt.timedelta(days=1)
            b = bars_mod.one_second_bars(trades, start, end, last_trade_before=prev_ts,
                                         last_price_before=prev_px)
            q = quote_proxies(trades, start, end, bid, ask)
            bid, ask = last_quotes(q)
            if trades.height:
                prev_ts, prev_px = trades["ts"][-1], float(trades["price"][-1])
            parts.append(q.with_columns(b["n_trades"], pl.lit(d).alias("date")))
        df = pl.concat(parts).with_columns(
            pl.col("n_trades").rolling_sum(window, min_samples=1).alias("activity"))
        med = df.group_by("date").agg(pl.col("activity").median().alias("m")).sort("date")
        limits = med.with_columns(pl.col("m").shift(1).alias("calm_limit")).select("date",
                                                                                   "calm_limit")
        df = (df.join(limits, on="date", how="left")
              .with_columns((pl.col("calm_limit").is_not_null()
                             & (pl.col("activity") <= pl.col("calm_limit"))).alias("calm"))
              .filter(pl.col("date").is_in(days)))
        out = inputs_path(segment, sym)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out, compression="zstd")
        log.info("wrote %s (%d rows)", out, df.height)


# ---------------------------------------------------------------- grid

def fees(study: Study, p2: dict, symbol: str, schedule: str | None = None) -> Fees:
    f = p2["fees"][schedule or p2["fees"]["primary"]]
    return Fees(f["maker"], f["taker"], study.half_spread(MARKET, symbol))


def variant_grid(p2: dict) -> list[dict]:
    g = p2["grid"]
    return [dict(zip(VARIANT_KEYS, v, strict=True)) for v in itertools.product(
        g["symbols"], p2["signal"]["horizons_s"], g["entry_quantiles"], g["execution"], g["exit"],
        g["filter"])]


def variant_key(p2: dict, v: dict) -> str:
    return runs.variant_key(p2["signal"]["model"], f"{v['execution']}/{v['exit']}/{v['filter']}",
                            v["horizon_s"], v["quantile"], MARKET, v["symbol"])


def _days(preds: pl.DataFrame, inputs: pl.DataFrame, model: str) -> list[tuple[dt.date, DayBook]]:
    df = preds.select("ts", "date", "last", "stale", pl.col(model).alias("pred")).join(
        inputs.select("ts", "bid", "ask", "min_sell", "max_buy", "calm"), on="ts", how="left"
    ).sort("ts")
    out = []
    for (d,), g in df.group_by("date", maintain_order=True):
        def a(c, g=g):
            return g[c].to_numpy().astype(float)
        out.append((d, DayBook(a("pred"), a("last"), g["stale"].to_numpy().astype(bool), a("bid"),
                               a("ask"), a("min_sell"), a("max_buy"),
                               g["calm"].fill_null(False).to_numpy().astype(bool))))
    return out


def run_grid(study: Study, p2: dict, segment: str, variants: list[dict],
             history_segments: tuple[str, ...] = ()) -> pl.DataFrame:
    """Daily results of ``variants`` on ``segment``. Thresholds use the predictions of the
    ``history_segments`` and of earlier days of this segment (never the same day)."""
    guard(study, segment, *history_segments)
    model = p2["signal"]["model"]
    ex = p2["execution"]
    rows = []
    for (sym, h), group in itertools.groupby(
            sorted(variants, key=lambda v: (v["symbol"], v["horizon_s"])),
            key=lambda v: (v["symbol"], v["horizon_s"])):
        group = list(group)
        preds = pl.read_parquet(pred_path(segment, sym, MARKET, h))
        days = _days(preds, pl.read_parquet(inputs_path(segment, sym)), model)
        # earlier segments enter the threshold pool whole, as in phase 1's holdout run
        hist = [np.abs(pl.read_parquet(pred_path(s, sym, MARKET, h))[model].to_numpy())
                for s in history_segments] or None
        f0, fb = fees(study, p2, sym), fees(study, p2, sym, "vip0_bnb")
        thresholds = {}
        for v in group:
            q = v["quantile"]
            if q not in thresholds:
                thresholds[q] = day_thresholds([np.abs(b.pred) for _, b in days], q, hist)
            rule = Rule(v["execution"], v["exit"], v["filter"], h, ex["order_ttl_s"],
                        p2["exit"]["signal_max_hold_mult"], ex["fill_rule"])
            touch = Rule(rule.execution, rule.exit, rule.filter, h, rule.ttl, rule.max_hold_mult,
                         "touch" if ex["fill_rule"] == "trade_through" else "trade_through")
            for (d, book), thr in zip(days, thresholds[q], strict=True):
                if not math.isfinite(thr):
                    continue
                tr = simulate_day(book, rule, thr)
                g = price_day(tr, book.last, None)
                tt = tr if rule.execution == "taker" else simulate_day(book, touch, thr)
                rows.append({
                    "segment": segment, **v, "date": d, "threshold": thr,
                    "n_trades": tr.n_trades, "unfilled_entries": tr.unfilled_entries,
                    "timed_out_exits": tr.taker_exits,
                    "gross": g["pnl"], "net": price_day(tr, book.last, f0)["pnl"],
                    "net_bnb": price_day(tr, book.last, fb)["pnl"],
                    "net_2x": price_day(tr, book.last, f0.scaled(2))["pnl"],
                    "net_alt_fill": price_day(tt, book.last, f0)["pnl"],
                    "maker_notional": g["maker_notional"], "taker_notional": g["taker_notional"],
                    "maker_fee": f0.maker, "taker_fee": f0.taker, "half_spread": f0.half_spread,
                })
        log.info("%s %s %s %ss: %d variants simulated", segment, sym, MARKET, h, len(group))
    return pl.DataFrame(rows)


def summarize(daily: pl.DataFrame) -> pl.DataFrame:
    """Per-variant summary, including the break-even cost and the fee frontier."""
    keys = ["segment", *VARIANT_KEYS]
    out = []
    for k, g in daily.group_by(keys, maintain_order=True):
        rec = dict(zip(keys, k, strict=True))
        trades = int(g["n_trades"].sum())
        tried = trades + int(g["unfilled_entries"].sum())
        gross, mn, tn = g["gross"].sum(), g["maker_notional"].sum(), g["taker_notional"].sum()
        m, t, hs = g["maker_fee"][0], g["taker_fee"][0], g["half_spread"][0]
        cost = m * mn + (t + hs) * tn
        rec.update({
            "n_days": g.height, "trades": trades, "trades_per_day": trades / g.height,
            "fill_rate": trades / tried if tried else float("nan"),
            "maker_share": mn / (mn + tn) if mn + tn > 0 else float("nan"),
            **{f"mean_{c}_bps": 1e4 * g[c].mean()
               for c in ("gross", "net", "net_bnb", "net_2x", "net_alt_fill")},
            **{f"sharpe_{c}": sharpe(g[c].to_numpy())
               for c in ("gross", "net", "net_bnb", "net_2x", "net_alt_fill")},
            "gross_bps_per_trade": 1e4 * gross / trades if trades else float("nan"),
            "break_even_bps": 1e4 * gross / (mn + tn) if mn + tn > 0 else float("nan"),
            "cost_bps": 1e4 * cost / (mn + tn) if mn + tn > 0 else float("nan"),
            "cover": gross / cost if cost > 0 else float("nan"),
            # fee frontier: gross = maker x MN + (taker + half spread) x TN is the break-even line
            "frontier_gross": gross, "frontier_maker_notional": mn, "frontier_taker_notional": tn,
            "break_even_taker_fee_bps": 1e4 * (gross - m * mn - hs * tn) / tn if tn > 0
            else float("nan"),
            "break_even_maker_fee_bps": 1e4 * (gross - (t + hs) * tn) / mn if mn > 0
            else float("nan"),
        })
        out.append(rec)
    return pl.DataFrame(out)


# ---------------------------------------------------------------- selection and tests

def _dsr(r: np.ndarray, n: int, var: float) -> dict:
    if np.isfinite(r).sum() > 2 and np.isfinite(var):
        d = deflated_sharpe_from_returns(r, n, var)
    else:
        d = dict.fromkeys(["sr", "sr0", "skew", "kurt", "dsr"], float("nan")) | {"t_obs": r.size}
    return {"n_trials": n, "var_sharpes": var, "sharpe_daily": d["sr"],
            "sharpe_annual": d["sr"] * SQRT_YEAR, "sr0": d["sr0"], "t_obs": d["t_obs"],
            "skew": d["skew"], "kurt": d["kurt"], "dsr": d["dsr"]}


def phase1_sharpes(path: Path) -> list[float]:
    """Latest development net Sharpe of each phase-1 variant (results/runs.csv)."""
    latest: dict[str, float] = {}
    for r in runs.read_runs(path):
        if r["segment"] == "dev" and r["sharpe_daily"] not in ("", "nan"):
            latest[r["variant"]] = float(r["sharpe_daily"])
    return list(latest.values())


def _winner(p2: dict, summary: pl.DataFrame) -> dict:
    """The development row with the highest selection metric among variants with enough
    trades. An undefined metric (NaN: constant daily P&L) is never selected; polars would
    otherwise sort NaN above every number."""
    if set(summary["segment"].unique()) != {"dev"}:
        raise ValueError("selection must read development rows only")
    metric = p2["selection"]["metric"]
    eligible = summary.filter((pl.col("trades") >= p2["selection"]["min_trades"])
                              & pl.col(metric).is_finite())
    if eligible.height == 0:
        raise ValueError("no variant has enough development trades and a finite "
                         f"{metric} to be selected")
    # highest metric; an exact tie goes to the smallest variant key, so the winner never
    # depends on row order
    return min(eligible.to_dicts(), key=lambda r: (-r[metric], variant_key(p2, r)))


def select(p2: dict, summary: pl.DataFrame, daily: pl.DataFrame, phase1_runs: Path) -> dict:
    """The selected variant (development rows only) and its deflated Sharpe."""
    best = _winner(p2, summary)
    sel = {k: best[k] for k in VARIANT_KEYS}
    r = _rows(daily, sel).sort("date")["net"].to_numpy()
    s2 = summary["sharpe_net"].drop_nans().drop_nulls().to_list()
    s1 = phase1_sharpes(phase1_runs)
    n1 = runs.n_variants(phase1_runs)   # every variant tried counts, finite Sharpe or not
    n2 = len(variant_grid(p2))
    var2 = float(np.var(s2, ddof=1)) if len(s2) > 1 else float("nan")
    both = s2 + s1
    var12 = float(np.var(both, ddof=1)) if len(both) > 1 else float("nan")
    return {"selected": sel, "selected_key": variant_key(p2, sel),
            "baseline": p2["evaluation"]["baseline"],
            "baseline_key": variant_key(p2, p2["evaluation"]["baseline"]),
            "dev": {k: best[k] for k in ("n_days", "trades", "mean_net_bps", "sharpe_net",
                                         "cover", "fill_rate")},
            "dsr_n144": _dsr(r, n2, var2),
            "dsr_n204": _dsr(r, n2 + n1, var12) | {"phase1_variants": n1}}


def _rows(daily: pl.DataFrame, v: dict) -> pl.DataFrame:
    expr = pl.lit(True)
    for k in VARIANT_KEYS:
        expr &= pl.col(k) == v[k]
    return daily.filter(expr)


def paired_test(p2: dict, daily: pl.DataFrame, selection: dict) -> dict:
    """Selected minus baseline, per day: bootstrap interval of the mean, and the cover rule."""
    ev = p2["evaluation"]
    s = _rows(daily, selection["selected"]).select("date", pl.col("net").alias("sel"))
    b = _rows(daily, selection["baseline"]).select("date", pl.col("net").alias("base"))
    both = s.join(b, on="date", how="full", coalesce=True).fill_null(0.0).sort("date")
    d = (both["sel"] - both["base"]).to_numpy()
    rng = np.random.default_rng(ev["seed"])
    if d.size:
        means = d[rng.integers(0, d.size, (ev["bootstrap_reps"], d.size))].mean(axis=1)
        lo, hi = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    else:
        lo = hi = float("nan")
    summ = summarize(pl.concat([_rows(daily, selection["selected"]),
                                _rows(daily, selection["baseline"])]).unique(maintain_order=True))
    cover = {variant_key(p2, r): r["cover"] for r in summ.iter_rows(named=True)}
    c_sel, c_base = cover.get(selection["selected_key"], float("nan")), \
        cover.get(selection["baseline_key"], float("nan"))
    better = bool(lo > 0 and c_sel > c_base)
    return {
        "segment": daily["segment"][0] if daily.height else None, "n_days": int(d.size),
        "mean_diff_bps": 1e4 * float(d.mean()) if d.size else float("nan"),
        "diff_ci_bps": [1e4 * lo, 1e4 * hi],
        "cover_selected": c_sel, "cover_baseline": c_base,
        "demonstrably_better": better,
        "selected_mean_net_bps": 1e4 * float(both["sel"].mean()) if d.size else float("nan"),
        "profitable": bool(d.size and both["sel"].mean() > 0),
        "same_variant": selection["selected_key"] == selection["baseline_key"],
    }


# ---------------------------------------------------------------- steps

def _write(df: pl.DataFrame, path: Path, lossless: bool = False) -> None:
    """8 decimals for reading; ``lossless`` keeps every float exactly (round-trip)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(path, float_precision=None if lossless else 8)


LOCK = "selection.lock"
# Any of these means holdout or forward results may have been seen: the selection is final.
_EVALUATED = (LOCK, "holdout_daily.csv", "holdout_test.json", "forward_daily.csv",
              "forward_test.json")


def _check_selection(p2: dict, out: Path, sel: dict) -> None:
    """The selection must be the development winner of the logged grid, unchanged."""
    logged = {r["variant"] for r in runs.read_runs(out / "phase2_runs.csv")}
    if {variant_key(p2, v) for v in variant_grid(p2)} != logged:
        raise ValueError("the grid differs from the development variants logged in "
                         "phase2_runs.csv; rerun nothing on the holdout until that is explained")
    winner = variant_key(p2, _winner(p2, pl.read_csv(out / "dev_variants.csv")))
    if not (sel["selected_key"] == variant_key(p2, sel["selected"]) == winner
            and sel["baseline_key"] == variant_key(p2, p2["evaluation"]["baseline"])
            == variant_key(p2, sel["baseline"])):
        raise ValueError(f"selection.json does not hold the development winner ({winner}) and the "
                         "registered baseline; rerun nothing until that is explained")


def _lock(out: Path, sel: dict, step: str) -> None:
    """Freeze the selection on disk *before* any holdout or forward result exists. A retry
    after a failed run may proceed only with the same selection."""
    lock = out / LOCK
    if lock.exists():
        held = json.loads(lock.read_text())
        if held["selected_key"] != sel["selected_key"]:
            raise SelectionFrozen(f"selection.json differs from the selection frozen by "
                                  f"{held['locked_by']} ({held['selected_key']})")
        return
    lock.write_text(json.dumps({"selected_key": sel["selected_key"],
                                "baseline_key": sel["baseline_key"], "locked_by": step,
                                "locked_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")},
                               indent=2) + "\n")


def assert_open(results: Path, step: str) -> None:
    """Refuse a step that may no longer run, before anything is rebuilt or written.

    ``search`` refuses once holdout or forward evaluation has started; ``holdout`` and
    ``forward`` each run once.
    """
    out = results / "phase2"
    if step == "search":
        seen = [f for f in _EVALUATED if (out / f).exists()]
        if seen:
            raise SelectionFrozen(f"holdout or forward evaluation has started ({', '.join(seen)}): "
                                  f"the development selection is final (remove {out} only to "
                                  "start phase 2 over, and say so)")
    elif (out / f"{step}_test.json").exists():
        raise SelectionFrozen(f"the phase-2 {step} test has run; it runs once")


def freeze_selection(p2: dict, results: Path, step: str) -> dict:
    """Check the selection and write ``selection.lock``. Runs before a holdout or forward step
    computes anything, so no result of those days can exist while the selection is open."""
    out = results / "phase2"
    sel = json.loads((out / "selection.json").read_text())
    _check_selection(p2, out, sel)
    _lock(out, sel, step)
    return sel


def search(study: Study, p2: dict, results: Path) -> dict:
    """Development days: every variant, logged against the budget; then the selection."""
    out = results / "phase2"
    assert_open(results, "search")
    variants = variant_grid(p2)
    daily = run_grid(study, p2, "dev", variants)
    summary = summarize(daily)
    runs_csv = out / "phase2_runs.csv"
    for r in summary.iter_rows(named=True):
        runs.log_run({"segment": "dev", "variant": variant_key(p2, r), "model": p2["signal"]["model"],
                      "feature": f"{r['execution']}/{r['exit']}/{r['filter']}",
                      "horizon_s": r["horizon_s"], "threshold": r["quantile"], "market": MARKET,
                      "symbol": r["symbol"], "n_days": r["n_days"], "sharpe_daily": r["sharpe_net"],
                      "sharpe_daily_gross": r["sharpe_gross"]},
                     runs_csv, budget=p2["grid"]["variant_budget"])
    _write(daily, out / "dev_daily.csv")
    _write(summary, out / "dev_variants.csv", lossless=True)   # the winner is recomputed from it
    sel = select(p2, summary, daily, results / "runs.csv")
    (out / "selection.json").write_text(json.dumps(sel, indent=2, default=str) + "\n")
    log.info("selected %s: dev Sharpe %.3f, DSR(144) %.3f", sel["selected_key"],
             sel["dev"]["sharpe_net"], sel["dsr_n144"]["dsr"])
    return sel


def holdout(study: Study, p2: dict, results: Path) -> dict:
    """Holdout days: all variants reported; the selected one tested against the baseline."""
    guard(study, "holdout")
    out = results / "phase2"
    assert_open(results, "holdout")
    sel = freeze_selection(p2, results, "holdout")
    grid = variant_grid(p2)
    daily = run_grid(study, p2, "holdout", grid, history_segments=("dev",))
    _write(daily, out / "holdout_daily.csv")
    _write(summarize(daily), out / "holdout_variants.csv")
    test = paired_test(p2, daily, sel)
    (out / "holdout_test.json").write_text(json.dumps(test, indent=2) + "\n")
    log.info("holdout: mean diff %.2f bp/day [%.2f, %.2f]; better=%s, profitable=%s",
             test["mean_diff_bps"], *test["diff_ci_bps"], test["demonstrably_better"],
             test["profitable"])
    return test


def forward(study: Study, p2: dict, results: Path) -> dict:
    """The confirmatory forward window: the selected variant and the baseline only."""
    guard(study, "forward")
    out = results / "phase2"
    assert_open(results, "forward")
    sel = freeze_selection(p2, results, "forward")
    pair = [sel["selected"], sel["baseline"]]
    pair = [dict(t) for t in {tuple(sorted(v.items())) for v in pair}]
    daily = run_grid(study, p2, "forward", pair, history_segments=("dev", "holdout"))
    if daily.height and not all(is_forward_day(d) for d in daily["date"].to_list()):
        raise ValueError("forward results contain non-forward days")
    _write(daily, out / "forward_daily.csv")
    test = paired_test(p2, daily, sel)
    (out / "forward_test.json").write_text(json.dumps(test, indent=2) + "\n")
    return test


def describe(sel: dict[str, Any]) -> str:
    v = sel["selected"]
    return (f"{v['symbol']} {v['horizon_s']}s q={v['quantile']} {v['execution']}/{v['exit']}/"
            f"{v['filter']}")


# ---------------------------------------------------------------- summary

def _md_table(df: pl.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join("" if x is None else f"{x:.3f}" if isinstance(x, float)
                                               else str(x) for x in r) + " |" for r in df.rows())


def _verdict(t: dict) -> list[str]:
    lo, hi = t["diff_ci_bps"]
    return [f"Days: {t['n_days']}. Selected minus baseline: **{t['mean_diff_bps']:+.2f} bp/day** "
            f"(95% day-bootstrap interval {lo:+.2f} to {hi:+.2f}). Break-even cover (gross / cost): "
            f"selected {t['cover_selected']:.3f}, baseline {t['cover_baseline']:.3f}.", "",
            f"* Demonstrably better than the baseline: **{'yes' if t['demonstrably_better'] else 'no'}**",
            f"* Profitable (mean daily net {t['selected_mean_net_bps']:+.2f} bp > 0): "
            f"**{'yes' if t['profitable'] else 'no'}**", ""]


def write_summary(results: Path) -> Path:
    """results/phase2/summary.md from whatever phase-2 outputs exist."""
    out = results / "phase2"
    parts = ["# Phase 2 results: execution-aware strategies", "",
             "Plan: [`PREREGISTRATION_PHASE2.md`](../../PREREGISTRATION_PHASE2.md). Every variant, "
             "every day: `dev_daily.csv`, `dev_variants.csv` (and `holdout_*`). P&L per unit of "
             "notional; bp = basis points.", ""]
    sel_path = out / "selection.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
        d, d1, d2 = sel["dev"], sel["dsr_n144"], sel["dsr_n204"]
        parts += ["## Selection (development days only)", "",
                  f"Selected: `{sel['selected_key']}` ({describe(sel)}). Development: "
                  f"{d['trades']} trades over {d['n_days']} days, mean net {d['mean_net_bps']:+.2f} "
                  f"bp/day, daily net Sharpe {d['sharpe_net']:.3f}.", "",
                  f"Deflated Sharpe: N = {d1['n_trials']}: SR0 {d1['sr0']:.3f}, **DSR {d1['dsr']:.3f}**; "
                  f"N = {d2['n_trials']}: SR0 {d2['sr0']:.3f}, **DSR {d2['dsr']:.3f}**.", "",
                  f"Baseline (phase-1 frozen variant): `{sel['baseline_key']}`.", ""]
    var_path = out / "dev_variants.csv"
    if var_path.exists():
        v = pl.read_csv(var_path)
        cols = ["symbol", "horizon_s", "quantile", "execution", "exit", "filter", "trades",
                "fill_rate", "mean_gross_bps", "mean_net_bps", "sharpe_net", "cover"]
        parts += ["## Development: top 10 variants by daily net Sharpe", "",
                  _md_table(v.sort("sharpe_net", descending=True, nulls_last=True)
                            .head(10).select(cols)), "",
                  "## Development: by execution style (mean over variants)", "",
                  _md_table(v.group_by("execution").agg(
                      pl.col("fill_rate").mean(), pl.col("mean_gross_bps").mean(),
                      pl.col("mean_net_bps").mean(), pl.col("cost_bps").mean(),
                      pl.col("cover").mean(), (pl.col("mean_net_bps") > 0).sum().alias(
                          "variants_net_positive")).sort("execution")), ""]
    for seg in ("holdout", "forward"):
        p = out / f"{seg}_test.json"
        if p.exists():
            parts += [f"## {seg.capitalize()} test (selected vs baseline)", "",
                      *_verdict(json.loads(p.read_text()))]
    parts += ["---", "", "Contains data from Binance Vision, CC BY-NC-SA 4.0.", ""]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary.md"
    path.write_text("\n".join(parts))
    return path
