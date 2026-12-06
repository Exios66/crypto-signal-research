"""One entry point for every step: ``python -m csr.pipeline {data,features,eval,report}``.

    data      download aggTrades + 1m klines for the study window, verify checksums,
              convert to Parquet, write reports/data_quality.md
    features  1-second bars, labels and features -> <data root>/derived/features/
    eval      development-day walk-forward IC tables -> results/
    report    figures -> site/figures/

``features`` and ``eval`` touch development days only. ``--segment holdout`` is
refused until the pre-registration is tagged and CSR_OPEN_HOLDOUT=1 is set.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

from csr import bars as bars_mod
from csr.config import REPO_ROOT, Study, assert_holdout_unlocked
from csr.cv import walk_forward_splits
from csr.data import feature_path, load_trades
from csr.features import basis_features, expected_sign, flow_col, flow_imbalance
from csr.features.reversal import day_quantile, decay, signed_large_counts
from csr.labels import forward_returns, label_col, label_end
from csr.metrics import summarize_ic
from csr.models import RidgeModel, SignModel, walk_forward_predict
from qdata import catalog, download, to_parquet

log = logging.getLogger("csr.pipeline")
RESULTS = REPO_ROOT / "results"


# --------------------------------------------------------------------------- data
def cmd_data(study: Study, args: argparse.Namespace) -> None:
    w = study["window"]
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            for ds, interval in (("aggTrades", None), ("klines", study["data"]["kline_interval"])):
                res = download.download(mkt, ds, sym, w["start"], w["end"], "daily", interval)
                bad = [r for r in res if r.status in ("failed", "missing")]
                for r in bad:
                    log.warning("%s %s: %s", r.status, r.spec.filename, r.detail)
    to_parquet.convert()
    con = catalog.connect()
    catalog.write_report(con, REPO_ROOT / "reports" / "data_quality.md")


# ----------------------------------------------------------------------- features
def segment_days(study: Study, segment: str) -> list[dt.date]:
    if segment == "dev":
        return study.dev_days
    assert_holdout_unlocked()
    return study.holdout_days


def build_market(study: Study, market: str, symbol: str, days: list[dt.date],
                 warmup: dt.date | None) -> pl.DataFrame:
    """Bars, labels, flow and large-trade features for one market, built day by day."""
    f = study["features"]
    all_days = ([warmup] if warmup else []) + days
    bar_parts, x_parts = [], []
    prev_thr = None
    for d in all_days:
        trades = load_trades(market, symbol, [d], study)
        start = dt.datetime.combine(d, dt.time(), dt.UTC)
        b = bars_mod.one_second_bars(trades, start, start + dt.timedelta(days=1))
        x_parts.append(signed_large_counts(trades, prev_thr, b["ts"]))
        prev_thr = day_quantile(trades, f["large_trade_quantile"])
        bar_parts.append(b)
        log.info("bars %s %s %s: %d trades", market, symbol, d, trades.height)
    bars = pl.concat(bar_parts)
    out = forward_returns(bars, study.horizons)
    out = out.with_columns(flow_imbalance(bars, f["flow_windows_s"]).drop("ts"))
    rev = decay(np.concatenate(x_parts), f["large_trade_decay_s"])
    return out.with_columns(pl.Series("large_rev", rev).fill_nan(None))


def cmd_features(study: Study, args: argparse.Namespace) -> None:
    days = segment_days(study, args.segment)
    i0 = study.days.index(days[0])
    warmup = study.days[i0 - 1] if i0 > 0 else None  # previous day: thresholds + rolling state
    f = study["features"]
    for sym in study["data"]["symbols"]:
        per_market = {m: build_market(study, m, sym, days, warmup) for m in study["data"]["markets"]}
        basis = basis_features(per_market["spot"], per_market["futures"],
                               f["basis_zscore_window_s"], f["basis_min_periods_s"])
        for mkt, df in per_market.items():
            df = (
                df.join(basis, on="ts", how="left")
                .with_columns(pl.col("ts").dt.date().alias("date"))
                .filter(pl.col("date").is_in(days))
            )
            out = feature_path(args.segment, sym, mkt)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(out, compression="zstd")
            log.info("wrote %s (%d rows)", out, df.height)


# --------------------------------------------------------------------------- eval
def feature_names(study: Study) -> list[str]:
    return [flow_col(w) for w in study["features"]["flow_windows_s"]] + ["basis_z", "large_rev"]


def cmd_eval(study: Study, args: argparse.Namespace) -> None:
    if args.segment != "dev":
        assert_holdout_unlocked()
    m, cv = study["metrics"], study["cv"]
    feats = feature_names(study)
    rows = []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            df = pl.read_parquet(feature_path(args.segment, sym, mkt))
            ts = df["ts"].dt.epoch("ns").to_numpy()
            day = df["date"].to_numpy()
            X_all = df.select(feats).to_numpy().astype(float)
            for h in study.horizons:
                y = df[label_col(h)].to_numpy().astype(float)
                folds = walk_forward_splits(ts, label_end(ts, h), study.dev_days,
                                            cv["min_train_days"], cv["embargo_s"])
                tested = np.zeros(len(df), bool)
                for fo in folds:
                    tested[fo.test_idx] = True
                models = {f"sign:{c}": (lambda c=c: SignModel(expected_sign(c)), [c]) for c in feats}
                models["ridge:all"] = (lambda: RidgeModel(study["models"]["ridge_alpha"]), feats)
                for name, (make, cols) in models.items():
                    X = X_all[:, [feats.index(c) for c in cols]]
                    pred = walk_forward_predict(make, X, y, folds)
                    s = summarize_ic(pred[tested], y[tested], day[tested],
                                     reps=m["bootstrap_reps"], block=m["bootstrap_block_days"],
                                     nw_lags=m["newey_west_lags"], seed=m["seed"])
                    rows.append({"segment": args.segment, "symbol": sym, "market": mkt,
                                 "horizon_s": h, "model": name, **s})
                    log.info("%s %s %4ss %-14s IC=%+.4f [%+.4f, %+.4f]", sym, mkt, h, name,
                             s["mean_ic"], s["ic_lo"], s["ic_hi"])
    args.results.mkdir(parents=True, exist_ok=True)
    out = args.results / f"{args.segment}_ic.csv"
    pl.DataFrame(rows).write_csv(out)
    log.info("wrote %s", out)


# ------------------------------------------------------------------------- report
def cmd_report(study: Study, args: argparse.Namespace) -> None:
    from csr import figures

    out_dir = REPO_ROOT / "site" / "figures"
    ic = args.results / "dev_ic.csv"
    if ic.exists():
        figures.ic_by_horizon(pl.read_csv(ic), out_dir / "ic_by_horizon.png")
        log.info("wrote %s", out_dir / "ic_by_horizon.png")
    else:
        log.warning("no %s yet; run `make eval`", ic)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["data", "features", "eval", "report"])
    p.add_argument("--config", type=Path, help="study TOML (default configs/study.toml)")
    p.add_argument("--segment", choices=["dev", "holdout"], default="dev")
    p.add_argument("--results", type=Path, default=RESULTS, help="results folder (default results/)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    study = Study.load(args.config)
    {"data": cmd_data, "features": cmd_features, "eval": cmd_eval, "report": cmd_report}[args.step](
        study, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
