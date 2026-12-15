"""Playground: a toxicity indicator for passive fills (adverse selection), on pre-window days.

Question. When a passive order fills, how much does the price then move against it,
and can that be predicted from what is known before the fill? Phase 2 trades with
passive orders; its main risk is filling exactly when the market is about to run over
the order. This study measures that risk directly from the tape, without phase 2's
signals or simulator, on days the pre-registered phases never use.

Fill events (USD-M futures, one-second bars, :mod:`csr.quotes` proxies). A buy order
posted at the end of second ``k-1`` at the bid proxy ``bid[k-1]`` fills in second ``k``
if a seller-initiated trade prints strictly below it (``min_sell[k] < bid[k-1]``, the
phase-2 trade-through rule); a sell order at ``ask[k-1]`` fills if ``max_buy[k] > ask[k-1]``.
Every second, on both sides, is a potential posting; only fills matter for P&L.

Markout (maker's view, bp): ``m_h = side * (last[k + h] / price - 1) * 1e4`` for
h in HORIZONS seconds (h = 0: the fill second's own last price). Positive is good for the
maker; ``adverse_h = -m_h``. Null when any bar in ``[k-1, k + h]`` is stale.

Indicators, all known at the end of second ``k-1`` (before the fill). Directional ones
(``s``, positive = upward pressure) are oriented per order as ``-side * s``, so a large
value is bad for that order in every case:

    flow_5s, flow_30s, flow_60s   order-flow imbalance (buy - sell) / (buy + sell)
    ret_10s, ret_60s              log return of the last price
    large_30s                     signed count of trades >= the previous day's 99.9% size
    depth_imb_02, depth_imb_1     (bid - ask) / (bid + ask) book depth within 0.2% / 1%
                                  (bookDepth snapshot at or before the bar's start)
and unsigned ones, the same for both sides:
    vpin                          mean |buy - sell| / volume over the last 50 volume buckets
                                  (bucket = previous day's volume / 50)
    intensity_10s                 trades in the last 10 s / previous day's median of that count
    rv_60s                        realized volatility of 1 s log returns over the last 60 s (bp)
    spread_ticks                  ask proxy - bid proxy, in units of the previous day's
                                  smallest positive price step

Evaluation:
* each indicator: daily Spearman IC with ``adverse_h`` over that day's fills, mean over
  days with a block-bootstrap interval; mean markout by within-day decile;
* a toxicity score: ridge on all indicators (standardized on the training days), fit
  walk forward by day on fills of earlier days only, predicting ``adverse_h``; its
  out-of-sample calibration (predicted vs realized by decile);
* a calibrated skip rule: do not post when the score exceeds the q-quantile of the
  training days' fitted scores. Scored per test day as the change in maker P&L
  (markout minus the maker fee, summed over fills kept) against posting always.

Each fill is one unit of notional and is scored on its own: no inventory, no queue
position (the trade-through rule stands in for it), and markouts of overlapping fills
are not independent. It measures fill quality, not a strategy's P&L.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

from csr import bars as bars_mod
from csr import runs
from csr.config import REPO_ROOT, Study
from csr.data import load_trades
from csr.metrics import summarize_ic
from csr.playground import assert_pre_window
from csr.quotes import last_quotes, quote_proxies
from qdata.paths import partition_dir

log = logging.getLogger("csr.playground.toxicity")
MARKET = "futures"
HORIZONS = [0, 5, 30, 60, 300]
SIGNED = ["flow_5s", "flow_30s", "flow_60s", "ret_10s", "ret_60s", "large_30s", "depth_imb_02",
          "depth_imb_1"]
UNSIGNED = ["vpin", "intensity_10s", "rv_60s", "spread_ticks"]
INDICATORS = SIGNED + UNSIGNED
MAKER_FEE_BPS = 2.0          # Binance USD-M VIP 0 maker fee, configs/phase2.toml
VPIN_BUCKETS = 50
DEPTH_MAX_AGE = dt.timedelta(minutes=2)
RESULTS = REPO_ROOT / "results" / "playground" / "toxicity"


# ---------------------------------------------------------------- per-second table

def _depth_table(symbol: str, days: list[dt.date], root: Path | None = None) -> pl.DataFrame | None:
    files = [partition_dir("bookDepth", MARKET, symbol, d, root) / "part-0.parquet" for d in days]
    files = [f for f in files if f.exists()]
    if not files:
        return None
    d = pl.concat([pl.read_parquet(f) for f in files]).with_columns(
        pl.col("ts").cast(pl.Datetime("ns", "UTC")))
    wide = d.filter(pl.col("percentage").is_in([-1.0, -0.2, 0.2, 1.0])).pivot(
        on="percentage", index="ts", values="depth", aggregate_function="first").sort("ts")
    cols = {c: c for c in wide.columns}
    def col(p):  # pivot names the columns after the float values
        return pl.col(next(k for k in cols if k != "ts" and float(k) == p))
    return wide.select(
        "ts",
        ((col(-0.2) - col(0.2)) / (col(-0.2) + col(0.2))).alias("depth_imb_02"),
        ((col(-1.0) - col(1.0)) / (col(-1.0) + col(1.0))).alias("depth_imb_1"),
    )


def flow_expr(w: int) -> pl.Expr:
    """Order-flow imbalance over the last ``w`` bars, in [-1, 1]; 0 when no trade.

    Rolling float sums keep a residual after the window empties, so 0/0 would come out as
    residual/residual (seen as values near 4); the integer trade count decides emptiness."""
    def roll(c):
        return pl.col(c).rolling_sum(w, min_samples=1)
    f = (roll("buy_vol") - roll("sell_vol")) / (roll("buy_vol") + roll("sell_vol"))
    return (pl.when(roll("n_trades") > 0).then(f.clip(-1.0, 1.0)).otherwise(0.0)
            .fill_nan(0.0).alias(f"flow_{w}s"))


def second_table(study: Study, symbol: str, days: list[dt.date],
                 root: Path | None = None) -> pl.DataFrame:
    """Bars, quote proxies and every indicator on the continuous 1 s grid of ``days``.

    The first day only warms up the previous-day normalisers (its rows are kept but
    its day-normalised indicators are null)."""
    assert_pre_window(days, study)
    parts, daily = [], []
    bid = ask = prev_ts = prev_px = None
    prev_thr = float("nan")              # 99.9% trade size of the previous day
    for d in days:
        tr = load_trades(MARKET, symbol, [d], study, root)
        start = dt.datetime.combine(d, dt.time(), dt.UTC)
        end = start + dt.timedelta(days=1)
        b = bars_mod.one_second_bars(tr, start, end, last_trade_before=prev_ts,
                                     last_price_before=prev_px)
        q = quote_proxies(tr, start, end, bid, ask)
        bid, ask = last_quotes(q)
        if tr.height:
            prev_ts, prev_px = tr["ts"][-1], float(tr["price"][-1])
        thr = float(tr["quantity"].quantile(0.999)) if tr.height else float("nan")
        steps = tr["price"].unique().sort().diff().drop_nulls()
        steps = steps.filter(steps > 1e-12)
        # Large = at least the *previous* day's 99.9% size, so a later trade of the same day
        # cannot change which earlier trades count. Null on the first (warm-up) day.
        large = (tr.filter(pl.col("quantity") >= prev_thr)
                 .group_by(pl.col("ts").dt.truncate("1s").alias("ts"))
                 .agg(pl.col("side").cast(pl.Float64).sum().alias("large")))
        sec = b.join(q, on="ts").join(large, on="ts", how="left").with_columns(
            (pl.col("large").fill_null(0.0) if math.isfinite(prev_thr)
             else pl.lit(None, pl.Float64)).alias("large"), pl.lit(d).alias("date"))
        prev_thr = thr
        daily.append({"date": d, "vol_day": float(b["volume"].sum()), "large_thr": thr,
                      "tick": float(steps.min()) if steps.len() else float("nan"),
                      "med_count_10s": float(b["n_trades"].rolling_sum(10, min_samples=1).median())})
        parts.append(sec)
    df = pl.concat(parts)
    # previous day's normalisers (the first day has none)
    prev = pl.DataFrame(daily).sort("date").with_columns(
        pl.col("vol_day", "tick", "med_count_10s").shift(1).name.prefix("prev_")).select(
        "date", "prev_vol_day", "prev_tick", "prev_med_count_10s")
    df = df.join(prev, on="date", how="left")
    lr = pl.col("last").log()
    r1 = lr.diff().fill_null(0.0)
    df = df.with_columns(
        *[flow_expr(w) for w in (5, 30, 60)],
        (lr - lr.shift(10)).alias("ret_10s"),
        (lr - lr.shift(60)).alias("ret_60s"),
        pl.col("large").rolling_sum(30, min_samples=1).alias("large_30s"),
        (pl.col("n_trades").rolling_sum(10, min_samples=1) / pl.col("prev_med_count_10s"))
        .alias("intensity_10s"),
        (1e4 * (r1 ** 2).rolling_sum(60, min_samples=60).sqrt()).alias("rv_60s"),
        ((pl.col("ask") - pl.col("bid")) / pl.col("prev_tick")).alias("spread_ticks"),
    )
    df = df.with_columns(pl.Series("vpin", vpin(df)))
    depth = _depth_table(symbol, days, root)
    if depth is not None:
        # Snapshot stamped T is used from the bar starting at T on, for at most DEPTH_MAX_AGE
        # (snapshots come every 30 s): a missing file or a gap leaves depth null, not stale.
        df = df.sort("ts").join_asof(depth, on="ts", strategy="backward", tolerance=DEPTH_MAX_AGE)
    else:
        df = df.with_columns(pl.lit(None, pl.Float64).alias("depth_imb_02"),
                             pl.lit(None, pl.Float64).alias("depth_imb_1"))
    return df


def vpin(df: pl.DataFrame, n_buckets: int = VPIN_BUCKETS) -> np.ndarray:
    """VPIN-style imbalance known at the end of each bar: mean over the last ``n_buckets``
    *completed* volume buckets of |buy - sell| / volume. Bucket size = previous day's
    volume / n_buckets; bars are assigned whole to the bucket their cumulative volume ends in."""
    size = df["prev_vol_day"].to_numpy() / n_buckets
    vol, buy, sell = (df[c].to_numpy() for c in ("volume", "buy_vol", "sell_vol"))
    ok = np.isfinite(size) & (size > 0)
    u = np.where(ok, vol / np.where(ok, size, 1.0), 0.0)
    buy, sell = np.where(ok, buy, 0.0), np.where(ok, sell, 0.0)   # no bucket size: no flow counted
    cum = np.cumsum(u)
    bucket = np.floor(cum).astype(np.int64)
    nb = int(bucket.max()) + 1 if bucket.size else 0
    b_buy = np.bincount(bucket, weights=buy, minlength=nb)
    b_sell = np.bincount(bucket, weights=sell, minlength=nb)
    tot = b_buy + b_sell
    with np.errstate(invalid="ignore", divide="ignore"):
        imb = np.where(tot > 0, np.abs(b_buy - b_sell) / tot, np.nan)
    roll = pl.Series(imb).rolling_mean(n_buckets, min_samples=n_buckets).to_numpy()
    # bucket j is complete at the end of a bar whose own bucket is > j
    done = bucket - 1
    out = np.where(done >= 0, roll[np.clip(done, 0, None)], np.nan)
    out[~np.isfinite(size) | (size <= 0)] = np.nan
    return out


# ---------------------------------------------------------------- fill events

def fill_events(sec: pl.DataFrame) -> pl.DataFrame:
    """One row per hypothetical passive fill: side, price, oriented indicators, markouts."""
    s = sec.sort("ts")
    n = s.height
    last = s["last"].to_numpy()
    stale = s["stale"].to_numpy().astype(bool)
    bid, ask = s["bid"].to_numpy(), s["ask"].to_numpy()
    min_sell, max_buy = s["min_sell"].to_numpy(), s["max_buy"].to_numpy()
    # stale anywhere in [k-1, k+h]: cumulative count of stale bars
    cs = np.concatenate([[0], np.cumsum(stale)])
    out = []
    for side, post, hit in ((1, bid, min_sell), (-1, ask, max_buy)):
        k = np.arange(1, n)
        p = post[:-1]
        with np.errstate(invalid="ignore"):
            filled = (hit[1:] < p) if side > 0 else (hit[1:] > p)
        filled &= np.isfinite(p) & ~stale[:-1]
        kk = k[filled]
        ev = {"ts": s["ts"].gather(kk), "date": s["date"].gather(kk),
              "side": np.full(kk.size, side, np.int8), "price": p[filled]}
        for h in HORIZONS:
            j = kk + h
            ok = j < n
            jj = np.where(ok, j, n - 1)
            clean = ok & ((cs[np.minimum(j, n - 1) + 1] - cs[kk - 1]) == 0)
            m = side * (last[jj] / ev["price"] - 1.0) * 1e4
            ev[f"m_{h}s"] = np.where(clean, m, np.nan)
        prev = kk - 1
        for c in SIGNED:
            ev[c] = -side * s[c].to_numpy().astype(float)[prev]
        for c in UNSIGNED:
            ev[c] = s[c].to_numpy().astype(float)[prev]
        out.append(pl.DataFrame(ev))
    # null, not NaN, so polars aggregations skip markouts that cross a stale bar
    return pl.concat(out).sort("ts", "side").with_columns(pl.col("^m_\\d+s$").fill_nan(None))


# ---------------------------------------------------------------- evaluation

def indicator_ic(ev: pl.DataFrame, reps: int, seed: int) -> pl.DataFrame:
    """Daily Spearman IC of each oriented indicator with the adverse markout."""
    day = ev["date"].to_numpy()
    rows = []
    for h in HORIZONS[1:]:
        y = -ev[f"m_{h}s"].to_numpy()
        for c in INDICATORS:
            x = ev[c].to_numpy()
            if not np.isfinite(x).any():
                continue
            s = summarize_ic(x, y, day, reps=reps, block=1, nw_lags=5, seed=seed)
            rows.append({"indicator": c, "horizon_s": h, **s})
    return pl.DataFrame(rows)


def decile_markouts(ev: pl.DataFrame) -> pl.DataFrame:
    """Mean markout by within-day decile of each indicator (1 = least toxic)."""
    out = []
    for c in INDICATORS:
        d = ev.filter(pl.col(c).is_finite()).with_columns(
            (pl.col(c).rank("ordinal").over("date") * 10 // (pl.len().over("date") + 1) + 1)
            .alias("decile"))
        if d.height == 0:
            continue
        agg = d.group_by("decile").agg(
            pl.len().alias("fills"), *[pl.col(f"m_{h}s").mean().alias(f"m_{h}s") for h in HORIZONS])
        out.append(agg.with_columns(pl.lit(c).alias("indicator")))
    return pl.concat(out).select("indicator", "decile", "fills", *[f"m_{h}s" for h in HORIZONS]) \
        .sort("indicator", "decile")


def _design(ev: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return ev.select(cols).to_numpy().astype(float)


MODELS = {"ridge_raw": None, "ridge_winsor": 0.5}   # name -> winsorizing percentile


def training_rows(label_end_ns: np.ndarray, y: np.ndarray, test_day: dt.date) -> np.ndarray:
    """Fills usable to fit a model for ``test_day``: the label (markout) has ended before
    the test day starts, so a fill late on the previous day whose markout reads the test
    day's prices is left out."""
    start = np.datetime64(test_day, "ns").astype(np.int64)
    return np.flatnonzero((label_end_ns < start) & np.isfinite(y))


def walk_forward_score(ev: pl.DataFrame, h: int, min_train_days: int = 5, alpha: float = 1.0,
                       max_train_rows: int = 400_000, seed: int = 0,
                       winsor: float | None = None) -> pl.DataFrame:
    """Out-of-sample toxicity score for adverse_h: ridge refit before every test day on all
    earlier days' fills, plus the training days' fitted-score quantiles for the skip rule.

    ``winsor`` (percent) clips every feature, and the training target, at the training
    rows' ``winsor`` and ``100 - winsor`` percentiles; the test day is clipped with the
    training bounds. Without it, fat tails (markouts of +-100 bp, spreads of 1000 ticks)
    drive the least-squares fit."""
    y_all = -ev[f"m_{h}s"].to_numpy().astype(float)
    X_all = _design(ev, INDICATORS)
    label_end = ev["ts"].dt.epoch("ns").to_numpy() + h * 1_000_000_000
    days = sorted(ev["date"].unique().to_list())
    date = ev["date"].to_numpy()
    rng = np.random.default_rng(seed)
    parts = []
    for i, d in enumerate(days):
        if i < min_train_days:
            continue
        cand = training_rows(label_end, y_all, d)
        cols = [j for j in range(len(INDICATORS)) if np.isfinite(X_all[cand, j]).any()]
        tr = cand[np.isfinite(X_all[np.ix_(cand, cols)]).all(axis=1)] if cols else cand[:0]
        if tr.size == 0:
            continue
        if tr.size > max_train_rows:
            tr = np.sort(rng.choice(tr, max_train_rows, replace=False))
        te = np.flatnonzero(date == np.datetime64(d))
        X, Xt, y = X_all[np.ix_(tr, cols)], X_all[np.ix_(te, cols)], y_all[tr]
        if winsor is not None:
            lo, hi = np.percentile(X, [winsor, 100 - winsor], axis=0)
            X, Xt = np.clip(X, lo, hi), np.clip(Xt, lo, hi)
            y = np.clip(y, *np.percentile(y, [winsor, 100 - winsor]))
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd
        beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(len(cols)), Z.T @ (y - y.mean()))
        fitted = Z @ beta + y.mean()
        pred = ((Xt - mu) / sd) @ beta + y.mean()
        qs = {f"thr_q{int(q * 100)}": float(np.quantile(fitted, q)) for q in (0.5, 0.8, 0.9)}
        parts.append(pl.DataFrame({"row": te, "score": pred}).with_columns(
            pl.lit(h).alias("horizon_s"), *[pl.lit(v).alias(k) for k, v in qs.items()]))
    if not parts:
        return pl.DataFrame()
    sc = pl.concat(parts)
    return ev.with_row_index("row").join(sc, on="row").drop("row")


def calibration(scored: pl.DataFrame, h: int) -> pl.DataFrame:
    """Out-of-sample: mean score vs realized adverse markout by pooled score decile."""
    d = scored.filter(pl.col("score").is_finite() & pl.col(f"m_{h}s").is_finite())
    d = d.with_columns((pl.col("score").rank("ordinal") * 10 // (pl.len() + 1) + 1).alias("decile"))
    return d.group_by("decile").agg(
        pl.len().alias("fills"), pl.col("score").mean().alias("predicted_adverse_bps"),
        (-pl.col(f"m_{h}s")).mean().alias("realized_adverse_bps")).sort("decile").with_columns(
        pl.lit(h).alias("horizon_s"))


def _boot_ci(x: np.ndarray, reps: int, seed: int) -> tuple[float, float]:
    """95% interval for the mean of per-day values, resampling days."""
    if x.size == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile(x[rng.integers(0, x.size, (reps, x.size))].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def skip_rule(scored: pl.DataFrame, h: int, fee_bps: float = MAKER_FEE_BPS,
              reps: int = 10_000, seed: int = 0) -> pl.DataFrame:
    """Per quantile: fills kept, markout of kept vs all, and two per-day gains per posted fill.

    ``gain_vs_post_always`` is the change in maker P&L (markout - fee, summed over the
    fills kept) against keeping every fill. While the average fill loses money net of the
    fee, skipping *any* share of fills raises it, so it mostly measures fee avoidance.
    ``selection_gain`` removes that: it is the gain over skipping the same share of fills
    at random, ``kept_share * (mean markout kept - mean markout all)``, the same with or
    without the fee. Only the second says whether the score picks the bad fills."""
    rows = []
    d = scored.filter(pl.col(f"m_{h}s").is_finite())
    for q in (50, 80, 90):
        # a fill with no score (a feature it needs is missing) is posted as usual
        keep = (pl.col("score").fill_nan(None) <= pl.col(f"thr_q{q}")).fill_null(True)
        m = pl.col(f"m_{h}s")
        per_day = d.group_by("date").agg(
            pl.len().alias("fills"), keep.sum().alias("kept"),
            (m - fee_bps).sum().alias("pnl_all"), ((m - fee_bps) * keep).sum().alias("pnl_kept"),
            m.mean().alias("m_all"), m.filter(keep).mean().alias("m_kept"),
        ).sort("date").with_columns((pl.col("kept") / pl.col("fills")).alias("share"))
        gain = ((per_day["pnl_kept"] - per_day["pnl_all"]) / per_day["fills"]).to_numpy()
        sel = (per_day["share"] * (per_day["m_kept"] - per_day["m_all"])).fill_null(0.0).to_numpy()
        g_lo, g_hi = _boot_ci(gain, reps, seed)
        s_lo, s_hi = _boot_ci(sel, reps, seed)
        rows.append({"horizon_s": h, "skip_above_quantile": q / 100, "test_days": per_day.height,
                     "kept_share": float(per_day["kept"].sum() / per_day["fills"].sum()),
                     "markout_all_bps": float(per_day["m_all"].mean()),
                     "markout_kept_bps": float(per_day["m_kept"].mean()),
                     "gain_vs_post_always_bps": float(gain.mean()) if gain.size else math.nan,
                     "gain_ci_lo": g_lo, "gain_ci_hi": g_hi,
                     "selection_gain_bps": float(sel.mean()) if sel.size else math.nan,
                     "selection_ci_lo": s_lo, "selection_ci_hi": s_hi,
                     "days_selection_positive": int((sel > 0).sum())})
    return pl.DataFrame(rows)


def markout_profile(ev: pl.DataFrame) -> pl.DataFrame:
    """Average fill: mean / median markout and share of losing fills, by horizon and side."""
    rows = []
    for side, g in [("both", ev), ("buy", ev.filter(pl.col("side") == 1)),
                    ("sell", ev.filter(pl.col("side") == -1))]:
        for h in HORIZONS:
            m = g[f"m_{h}s"].drop_nans().drop_nulls()
            rows.append({"side": side, "horizon_s": h, "fills": m.len(), "mean_bps": m.mean(),
                         "median_bps": m.median(), "share_negative": float((m < 0).mean()),
                         "share_zero": float((m == 0).mean())})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- driver

def run(study: Study, symbols: list[str], days: list[dt.date], out: Path, reps: int = 10_000,
        seed: int = 20261211) -> dict:
    assert_pre_window(days, study)
    out.mkdir(parents=True, exist_ok=True)
    runs_csv = out / "runs.csv"
    summary: dict = {"days": [str(days[0]), str(days[-1])], "warmup_day": str(days[0]),
                     "symbols": symbols, "horizons_s": HORIZONS, "maker_fee_bps": MAKER_FEE_BPS}
    ics, deciles, calib, skips, profiles, score_ics = [], [], [], [], [], []
    for sym in symbols:
        sec = second_table(study, sym, days)
        ev = fill_events(sec).filter(pl.col("date") != days[0])   # day 1 is warm-up only
        del sec
        summary[f"{sym}_fills"] = ev.height
        summary[f"{sym}_fills_per_day"] = ev.height / max(ev["date"].n_unique(), 1)
        ic = indicator_ic(ev, reps, seed).with_columns(pl.lit(sym).alias("symbol"))
        ics.append(ic)
        profiles.append(markout_profile(ev).with_columns(pl.lit(sym).alias("symbol")))
        deciles.append(decile_markouts(ev).with_columns(pl.lit(sym).alias("symbol")))
        for r in ic.iter_rows(named=True):
            runs.log_run({"segment": "pre_window", "variant": f"tox|{r['indicator']}|{r['horizon_s']}s|{sym}",
                          "model": "indicator", "feature": r["indicator"], "horizon_s": r["horizon_s"],
                          "market": MARKET, "symbol": sym, "mean_ic": r["mean_ic"],
                          "n_days": r["n_days"]}, runs_csv)
        for (model, winsor), h in itertools.product(MODELS.items(), (5, 30, 60, 300)):
            scored = walk_forward_score(ev, h, seed=seed, winsor=winsor)
            if scored.height == 0:
                continue
            tag = [pl.lit(sym).alias("symbol"), pl.lit(model).alias("model")]
            calib.append(calibration(scored, h).with_columns(*tag))
            sk = skip_rule(scored, h, reps=reps, seed=seed).with_columns(*tag)
            skips.append(sk)
            sic = summarize_ic(scored["score"].to_numpy(), -scored[f"m_{h}s"].to_numpy(),
                               scored["date"].to_numpy(), reps=reps, seed=seed)
            score_ics.append({"symbol": sym, "model": model, "horizon_s": h, **sic})
            for r in sk.iter_rows(named=True):
                runs.log_run({"segment": "pre_window",
                              "variant": f"tox|{model}_skip_q{r['skip_above_quantile']}|{h}s|{sym}",
                              "model": model, "feature": "all", "horizon_s": h,
                              "threshold": r["skip_above_quantile"], "market": MARKET, "symbol": sym,
                              "mean_ic": sic["mean_ic"], "n_days": r["test_days"]}, runs_csv)
        log.info("%s: %d fills", sym, ev.height)
    tables = {"indicator_ic": pl.concat(ics), "decile_markouts": pl.concat(deciles),
              "markout_profile": pl.concat(profiles)}
    if calib:   # no score tables when no day has enough earlier days to train on
        tables |= {"score_calibration": pl.concat(calib), "skip_rule": pl.concat(skips),
                   "score_ic": pl.DataFrame(score_ics)}
    else:
        log.warning("no test day has %d earlier days to train on: indicator tables only", 5)
    for name, df in tables.items():
        df.write_csv(out / f"{name}.csv", float_precision=5)
    summary["n_variants_logged"] = runs.n_variants(runs_csv, segment="pre_window")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    from csr.playground.toxicity_figures import all_figures
    all_figures(out)
    return summary


def fetch(symbols: list[str], start: dt.date, end: dt.date) -> None:
    """Download, checksum-verify and convert the futures aggTrades and bookDepth files.
    Raw files and Parquet stay under QDATA_ROOT, outside git (Binance licence)."""
    from qdata import download, to_parquet
    bad = [f"{r.status} {r.spec.filename} {r.detail}"
           for sym in symbols for ds in ("aggTrades", "bookDepth")
           for r in download.download(MARKET, ds, sym, str(start), str(end))
           if r.status in ("failed", "missing")]
    if bad:
        raise RuntimeError("download problems:\n" + "\n".join(bad))
    for ds in ("aggTrades", "bookDepth"):
        to_parquet.convert(dataset=ds, market=MARKET)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2026-09-06")
    p.add_argument("--end", default="2026-10-05")
    p.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--reps", type=int, default=10_000)
    p.add_argument("--figures-only", action="store_true", help="redraw charts from the CSVs")
    p.add_argument("--download", action="store_true", help="fetch the data first")
    args = p.parse_args(argv)
    if args.figures_only:
        from csr.playground.toxicity_figures import all_figures
        print("\n".join(map(str, all_figures(args.out))))
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        datefmt="%H:%M:%S")
    s, e = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    days = [s + dt.timedelta(days=i) for i in range((e - s).days + 1)]
    assert_pre_window(days)
    if args.download:
        fetch(args.symbols, s, e)
    print(json.dumps(run(Study.load(), args.symbols, days, args.out, args.reps), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
