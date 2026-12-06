"""Walk-forward out-of-sample predictions and IC tables.

For each symbol, market and horizon, every model in the pre-registered grid (each
feature alone with its expected sign, plus ridge on all features) is fit walk
forward. Predictions are saved so the strategy search, robustness cuts and the
holdout run reuse exactly the same numbers.

Development: test days are development days after ``min_train_days``.
Holdout: the feature tables of both segments are stacked and the walk forward
continues, so holdout day k trains on every earlier day (development included).
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import numpy as np
import polars as pl

from csr.config import Study, assert_holdout_unlocked
from csr.cv import walk_forward_splits
from csr.data import feature_path
from csr.features import expected_sign, flow_col
from csr.labels import label_col, label_end
from csr.metrics import daily_ic, hit_rate, summarize_ic
from csr.models import RidgeModel, SignModel, walk_forward_predict
from qdata.paths import derived_root

log = logging.getLogger("csr.evaluate")


def feature_names(study: Study) -> list[str]:
    return [flow_col(w) for w in study["features"]["flow_windows_s"]] + ["basis_z", "large_rev"]


def model_grid(study: Study) -> dict[str, tuple]:
    """Model name -> (factory, feature columns)."""
    feats = feature_names(study)
    grid = {f"sign:{c}": (lambda c=c: SignModel(expected_sign(c)), [c]) for c in feats}
    grid["ridge:all"] = (lambda: RidgeModel(study["models"]["ridge_alpha"]), feats)
    return grid


def pred_path(segment: str, symbol: str, market: str, h: int, root: Path | None = None) -> Path:
    return (root or derived_root()) / "preds" / f"segment={segment}" / f"symbol={symbol}" \
        / f"market={market}" / f"h={h}" / "part-0.parquet"


def load_segment_table(study: Study, segment: str, symbol: str, market: str) -> pl.DataFrame:
    if segment == "dev":
        return pl.read_parquet(feature_path("dev", symbol, market))
    assert_holdout_unlocked()
    return pl.concat([pl.read_parquet(feature_path("dev", symbol, market)),
                      pl.read_parquet(feature_path("holdout", symbol, market))], how="vertical")


def test_days_and_min_train(study: Study, segment: str) -> tuple[list[dt.date], int]:
    if segment == "dev":
        return study.dev_days, study["cv"]["min_train_days"]
    assert_holdout_unlocked()
    return study.days, len(study.dev_days)


def predict_one(study: Study, df: pl.DataFrame, h: int, days: list[dt.date],
                min_train: int) -> pl.DataFrame:
    """OOS predictions of every model for one horizon; only test rows are returned."""
    feats = feature_names(study)
    ts = df["ts"].dt.epoch("ns").to_numpy()
    y = df[label_col(h)].to_numpy().astype(float)
    X_all = df.select(feats).to_numpy().astype(float)
    folds = walk_forward_splits(ts, label_end(ts, h), days, min_train, study["cv"]["embargo_s"])
    tested = np.zeros(len(df), bool)
    for f in folds:
        tested[f.test_idx] = True
    cols = {"ts": df["ts"].filter(pl.Series(tested)), "date": df["date"].filter(pl.Series(tested)),
            "last": df["last"].filter(pl.Series(tested)), "y": y[tested]}
    for name, (make, use) in model_grid(study).items():
        X = X_all[:, [feats.index(c) for c in use]]
        cols[name] = walk_forward_predict(make, X, y, folds)[tested]
    return pl.DataFrame(cols)


def ic_rows(study: Study, preds: pl.DataFrame, meta: dict) -> tuple[list[dict], list[dict]]:
    """Summary IC rows and daily IC rows for every model column in ``preds``."""
    m = study["metrics"]
    y, day = preds["y"].to_numpy(), preds["date"].to_numpy()
    summary, daily = [], []
    for name in model_grid(study):
        p = preds[name].to_numpy()
        s = summarize_ic(p, y, day, reps=m["bootstrap_reps"], block=m["bootstrap_block_days"],
                         nw_lags=m["newey_west_lags"], seed=m["seed"])
        summary.append({**meta, "model": name, **s})
        days, ic = daily_ic(p, y, day)
        for d, v in zip(days, ic, strict=True):
            mask = day == d
            daily.append({**meta, "model": name, "date": d, "ic": v,
                          "hit_rate": hit_rate(p[mask], y[mask])})
    return summary, daily


def run(study: Study, segment: str, results: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    days, min_train = test_days_and_min_train(study, segment)
    summary, daily = [], []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            df = load_segment_table(study, segment, sym, mkt)
            for h in study.horizons:
                preds = predict_one(study, df, h, days, min_train)
                out = pred_path(segment, sym, mkt, h)
                out.parent.mkdir(parents=True, exist_ok=True)
                preds.write_parquet(out, compression="zstd")
                meta = {"segment": segment, "symbol": sym, "market": mkt, "horizon_s": h}
                s, d = ic_rows(study, preds, meta)
                summary += s
                daily += d
                for r in s:
                    log.info("%s %-7s %4ss %-14s IC=%+.4f [%+.4f, %+.4f] hit=%.3f", sym, mkt, h,
                             r["model"], r["mean_ic"], r["ic_lo"], r["ic_hi"], r["hit_rate"])
    results.mkdir(parents=True, exist_ok=True)
    s_df, d_df = pl.DataFrame(summary), pl.DataFrame(daily)
    s_df.write_csv(results / f"{segment}_ic.csv")
    d_df.write_csv(results / f"{segment}_daily_ic.csv")
    return s_df, d_df
