"""End to end on synthetic Parquet: features and eval run, outputs have the right shape."""

import datetime as dt
from argparse import Namespace

import polars as pl
import pytest

from csr.config import Study
from csr.data import feature_path
from csr.pipeline import cmd_eval, cmd_features
from qdata.paths import partition_dir
from tests.conftest import make_trades

START = dt.date(2026, 11, 1)


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setenv("QDATA_ROOT", str(tmp_path / "qd"))
    cfg = Study.load().raw
    cfg = {**cfg,
           "window": {"start": "2026-11-01", "end": "2026-11-05", "dev_days": 4, "holdout_days": 1},
           "data": {**cfg["data"], "symbols": ["BTCUSDT"]},
           "labels": {"horizons_s": [1, 30]},
           "cv": {"min_train_days": 2, "embargo_s": 300},
           "metrics": {**cfg["metrics"], "bootstrap_reps": 200}}
    for mkt, seed in (("spot", 1), ("futures", 2)):
        tr = make_trades(5, 4000, seed=seed, start=START)
        for (d,), part in tr.group_by(pl.col("ts").dt.date(), maintain_order=True):
            out = partition_dir("aggTrades", mkt, "BTCUSDT", d)
            out.mkdir(parents=True)
            part.write_parquet(out / "part-0.parquet")
    return Study(cfg)


def test_features_and_eval(study, tmp_path):
    cmd_features(study, Namespace(segment="dev"))
    df = pl.read_parquet(feature_path("dev", "BTCUSDT", "futures"))
    assert df.height == 4 * 86_400
    assert df["date"].unique().sort().to_list() == study.dev_days
    for c in ["ret_1s", "ret_30s", "flow_1s", "flow_60s", "basis_z", "large_rev"]:
        assert c in df.columns
    # first study day has no previous day, so no large-trade threshold
    assert df.filter(pl.col("date") == START)["large_rev"].null_count() == 86_400
    # labels at the end of the last dev day stay null: no peeking into the holdout
    assert df["ret_30s"].tail(30).null_count() == 30

    res = tmp_path / "results"
    cmd_eval(study, Namespace(segment="dev", results=res))
    ic = pl.read_csv(res / "dev_ic.csv")
    assert ic.height == 2 * 2 * 7  # markets x horizons x (6 sign models + ridge)
    assert set(ic["n_days"].to_list()) <= {2}
