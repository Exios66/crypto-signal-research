"""Walk-forward out-of-sample predictions and IC tables (the primary analysis).

For each symbol, market and horizon, every model in the pre-registered grid is fit
walk forward: each feature alone with its registered sign, plus ridge on all
features. Predictions are saved so the strategy search, the robustness cuts and the
holdout run reuse exactly the same numbers.

Each model is scored against two labels: the pre-registered forward return
(``label = "ret"``) and the skip-one-bar robustness label (``label = "ret_skip1"``),
which delays entry by one bar to rule out bid-ask bounce. Models are only ever
trained on the primary label.

Development: test days are development days after ``min_train_days``.
Holdout: the feature tables of both segments are stacked and the walk forward
continues, so holdout day k trains on every earlier day (development included) and
only holdout days are scored.
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import numpy as np
import polars as pl

from csr.config import (
    Study,
    assert_forward_unlocked,
    assert_holdout_unlocked,
    forward_days,
    load_phase2,
)
from csr.cv import walk_forward_splits
from csr.data import feature_path
from csr.features import flow_col, registered_sign
from csr.labels import label_col, label_end
from csr.metrics import daily_ic, hit_rate, summarize_ic
from csr.models import RidgeModel, SignModel, walk_forward_predict
from qdata.paths import derived_root

log = logging.getLogger("csr.evaluate")
LABELS = {"ret": 0, "ret_skip1": 1}  # label name -> bars of entry delay


def feature_names(study: Study) -> list[str]:
    return [flow_col(w) for w in study["features"]["flow_windows_s"]] + ["basis_z", "large_rev"]


def model_grid(study: Study, market: str) -> dict[str, tuple]:
    """Model name -> (factory, feature columns) for one market."""
    feats = feature_names(study)
    grid = {}
    for c in feats:
        sign = registered_sign(c, market)
        if sign is not None:
            grid[f"sign:{c}"] = (lambda s=sign: SignModel(s), [c])
    grid["ridge:all"] = (lambda: RidgeModel(study["models"]["ridge_alpha"]), feats)
    return grid


def pred_path(segment: str, symbol: str, market: str, h: int, root: Path | None = None) -> Path:
    return (root or derived_root()) / "preds" / f"segment={segment}" / f"symbol={symbol}" \
        / f"market={market}" / f"h={h}" / "part-0.parquet"


SEGMENTS = ("dev", "holdout", "forward")


def _unlock(segment: str) -> None:
    if segment not in SEGMENTS:
        raise ValueError(f"unknown segment {segment}")
    if segment != "dev":
        assert_holdout_unlocked()
    if segment == "forward":
        assert_forward_unlocked()


def load_segment_table(study: Study, segment: str, symbol: str, market: str) -> pl.DataFrame:
    """The segment's feature table stacked after every earlier segment's."""
    _unlock(segment)
    upto = SEGMENTS[: SEGMENTS.index(segment) + 1]
    return pl.concat([pl.read_parquet(feature_path(s, symbol, market)) for s in upto],
                     how="vertical")


def scored_days(study: Study, segment: str) -> list[dt.date]:
    """The days a segment's predictions are scored on."""
    _unlock(segment)
    if segment == "dev":
        return study.dev_days
    if segment == "holdout":
        return study.holdout_days
    return forward_days(load_phase2())


def test_days_and_min_train(study: Study, segment: str) -> tuple[list[dt.date], int]:
    """All days up to the segment's last, and how many come first as training only.

    Holdout (forward) day k trains on every earlier day, development (and holdout) included."""
    _unlock(segment)
    if segment == "dev":
        return study.dev_days, study["cv"]["min_train_days"]
    if segment == "holdout":
        return study.days, len(study.dev_days)
    return study.days + forward_days(load_phase2()), len(study.days)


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
            "last": df["last"].filter(keep), "stale": df["stale"].filter(keep),
            "y": y[tested], "y_skip1": df[label_col(h, 1)].to_numpy().astype(float)[tested]}
    for name, (make, use) in model_grid(study, market).items():
        X = X_all[:, [feats.index(c) for c in use]]
        cols[name] = walk_forward_predict(make, X, y, folds)[tested]
    return pl.DataFrame(cols)


def model_columns(preds: pl.DataFrame) -> list[str]:
    return [c for c in preds.columns if c.startswith(("sign:", "ridge:"))]


def ic_rows(study: Study, preds: pl.DataFrame, meta: dict) -> tuple[list[dict], list[dict]]:
    """Summary and daily IC rows for every model column, against both labels."""
    m = study["metrics"]
    day = preds["date"].to_numpy()
    summary, daily = [], []
    for label, ycol in (("ret", "y"), ("ret_skip1", "y_skip1")):
        y = preds[ycol].to_numpy()
        for name in model_columns(preds):
            p = preds[name].to_numpy()
            s = summarize_ic(p, y, day, reps=m["bootstrap_reps"], block=m["bootstrap_block_days"],
                             nw_lags=m["newey_west_lags"], seed=m["seed"])
            summary.append({**meta, "label": label, "model": name, **s})
            days, ic = daily_ic(p, y, day)
            for d, v in zip(days, ic, strict=True):
                mask = day == d
                daily.append({**meta, "label": label, "model": name, "date": d, "ic": v,
                              "hit_rate": hit_rate(p[mask], y[mask])})
    return summary, daily


def run(study: Study, segment: str, results: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Predictions for every symbol x market x horizon; writes <segment>_ic.csv and
    <segment>_daily_ic.csv to ``results``."""
    days, min_train = test_days_and_min_train(study, segment)
    summary, daily = [], []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            df = load_segment_table(study, segment, sym, mkt)
            for h in study.horizons:
                preds = predict_one(study, df, mkt, h, days, min_train)
                if segment != "dev":  # score this segment only; earlier days were training data
                    preds = preds.filter(pl.col("date").is_in(scored_days(study, segment)))
                out = pred_path(segment, sym, mkt, h)
                out.parent.mkdir(parents=True, exist_ok=True)
                preds.write_parquet(out, compression="zstd")
                meta = {"segment": segment, "symbol": sym, "market": mkt, "horizon_s": h}
                s, d = ic_rows(study, preds, meta)
                summary += s
                daily += d
                for r in s:
                    if r["label"] == "ret":
                        log.info("%s %-7s %4ss %-14s IC=%+.4f [%+.4f, %+.4f] hit=%.3f", sym, mkt, h,
                                 r["model"], r["mean_ic"], r["ic_lo"], r["ic_hi"], r["hit_rate"])
            del df
    results.mkdir(parents=True, exist_ok=True)
    s_df, d_df = pl.DataFrame(summary), pl.DataFrame(daily)
    s_df.write_csv(results / f"{segment}_ic.csv", float_precision=6)
    d_df.write_csv(results / f"{segment}_daily_ic.csv", float_precision=6)
    return s_df, d_df
