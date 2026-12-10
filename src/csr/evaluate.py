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
from csr.models import RidgeModel, SignModel, UnivariateOLS, walk_forward_predict
from qdata.paths import derived_root

log = logging.getLogger("csr.evaluate")


def feature_names(study: Study) -> list[str]:
    return [flow_col(w) for w in study["features"]["flow_windows_s"]] + ["basis_z", "large_rev"]


def sign_features(study: Study, market: str) -> list[str]:
    """Features with a pre-registered sign for this market's returns.

    H2 (basis) is registered for futures returns only, so spot gets no basis sign model.
    """
    feats = feature_names(study)
    return [c for c in feats if not (c == "basis_z" and market != "futures")]


def model_grid(study: Study, market: str) -> dict[str, tuple]:
    """Model name -> (factory, feature columns).

    * ``sign:<f>``  pre-registered sign x feature (no fitting): the primary H1-H3 tests
    * ``ols:<f>``   one-variable regression fit walk forward (sign learned from data)
    * ``ridge:all`` ridge on every feature
    """
    feats = feature_names(study)
    grid = {f"sign:{c}": (lambda c=c: SignModel(expected_sign(c)), [c])
            for c in sign_features(study, market)}
    grid |= {f"ols:{c}": (UnivariateOLS, [c]) for c in feats}
    grid["ridge:all"] = (lambda: RidgeModel(study["models"]["ridge_alpha"]), feats)
    return grid


def pred_path(segment: str, symbol: str, market: str, h: int, root: Path | None = None) -> Path:
    return (root or derived_root()) / "preds" / f"segment={segment}" / f"symbol={symbol}" \
        / f"market={market}" / f"h={h}" / "part-0.parquet"


def load_segment_table(study: Study, segment: str, symbol: str, market: str) -> pl.DataFrame:
    if segment == "dev":
        return pl.read_parquet(feature_path("dev", symbol, market))
    assert_holdout_unlocked(study.raw["window"])
    return pl.concat([pl.read_parquet(feature_path("dev", symbol, market)),
                      pl.read_parquet(feature_path("holdout", symbol, market))], how="vertical")


def test_days_and_min_train(study: Study, segment: str) -> tuple[list[dt.date], int]:
    if segment == "dev":
        return study.dev_days, study["cv"]["min_train_days"]
    assert_holdout_unlocked(study.raw["window"])
    return study.days, len(study.dev_days)


def predict_one(study: Study, df: pl.DataFrame, market: str, h: int, days: list[dt.date],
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
    keep = pl.Series(tested)
    cols = {"ts": df["ts"].filter(keep), "date": df["date"].filter(keep),
            "last": df["last"].filter(keep), "y": y[tested]}
    skip = label_col(h, 1)
    if skip in df.columns:
        cols["y_skip1"] = df[skip].to_numpy().astype(float)[tested]
    for c in feats:  # raw features kept for robustness cuts
        cols[f"x:{c}"] = X_all[tested, feats.index(c)]
    for name, (make, use) in model_grid(study, market).items():
        X = X_all[:, [feats.index(c) for c in use]]
        cols[name] = walk_forward_predict(make, X, y, folds)[tested]
    return pl.DataFrame(cols)


def model_columns(preds: pl.DataFrame) -> list[str]:
    return [c for c in preds.columns if c.split(":")[0] in ("sign", "ols", "ridge")]


def ic_rows(study: Study, preds: pl.DataFrame, meta: dict,
            label: str = "y") -> tuple[list[dict], list[dict]]:
    """Summary IC rows and daily IC rows for every model column in ``preds``."""
    m = study["metrics"]
    y, day = preds[label].to_numpy(), preds["date"].to_numpy()
    summary, daily = [], []
    for name in model_columns(preds):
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


def _reusable(out: Path, features: Path, study: Study, market: str) -> bool:
    """A saved prediction file newer than its features, with every model column."""
    if not out.exists() or out.stat().st_mtime < features.stat().st_mtime:
        return False
    cols = set(pl.read_parquet_schema(out))
    return set(model_grid(study, market)) <= cols


def run(study: Study, segment: str, results: Path,
        reuse_preds: bool = False) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Predictions and IC tables. ``reuse_preds`` resumes from saved predictions that are
    newer than their feature tables (e.g. after an interrupted run); settings that change
    the models (ridge alpha, CV) need a fresh run without it."""
    days, min_train = test_days_and_min_train(study, segment)
    summary, daily = [], []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            df = None
            for h in study.horizons:
                out = pred_path(segment, sym, mkt, h)
                if reuse_preds and _reusable(out, feature_path(segment, sym, mkt), study, mkt):
                    preds = pl.read_parquet(out)
                    log.info("reusing %s", out)
                else:
                    if df is None:
                        df = load_segment_table(study, segment, sym, mkt)
                    preds = predict_one(study, df, mkt, h, days, min_train)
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
