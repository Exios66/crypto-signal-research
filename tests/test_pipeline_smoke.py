"""End to end on synthetic Parquet: features -> eval -> search -> report, and the holdout run."""

import datetime as dt
from argparse import Namespace

import polars as pl
import pytest

from csr import config
from csr.config import HoldoutLocked, Study
from csr.data import feature_path
from csr.pipeline import cmd_eval, cmd_features, cmd_holdout, cmd_report, cmd_search
from qdata.paths import partition_dir
from tests.conftest import make_trades

START = dt.date(2026, 11, 1)
N_DAYS, DEV = 5, 4


@pytest.fixture
def study(tmp_path, monkeypatch):
    return make_study(tmp_path, monkeypatch)


def make_study(tmp_path, monkeypatch) -> Study:
    """A 5-day window (4 development + 1 holdout) that replaces the canonical one."""
    monkeypatch.setenv("QDATA_ROOT", str(tmp_path / "qd"))
    cfg = Study.load().raw
    window = {"start": "2026-11-01", "end": "2026-11-05", "dev_days": DEV, "holdout_days": 1}
    cfg = {**cfg, "window": window,
           "data": {**cfg["data"], "symbols": ["BTCUSDT"]},
           "labels": {"horizons_s": [1, 30]},
           "cv": {"min_train_days": 2, "embargo_s": 300},
           "metrics": {**cfg["metrics"], "bootstrap_reps": 200},
           "search": {**cfg["search"], "variant_budget": 12},
           "costs": {**cfg["costs"], "half_spread_bps": {
               "spot_BTCUSDT": 0.01, "futures_BTCUSDT": 0.01}}}
    holdout = frozenset([dt.date(2026, 11, 5)])
    monkeypatch.setattr(config, "canonical_holdout_days", lambda: holdout)
    for mkt, seed in (("spot", 1), ("futures", 2)):
        tr = make_trades(N_DAYS, 4000, seed=seed, start=START)
        for (d,), part in tr.group_by(pl.col("ts").dt.date(), maintain_order=True):
            out = partition_dir("aggTrades", mkt, "BTCUSDT", d)
            out.mkdir(parents=True)
            part.write_parquet(out / "part-0.parquet")
    return Study(cfg)


def test_dev_pipeline_end_to_end(study, tmp_path, monkeypatch):
    res = tmp_path / "results"
    args = Namespace(segment="dev", results=res)
    cmd_features(study, args)
    df = pl.read_parquet(feature_path("dev", "BTCUSDT", "futures"))
    assert df.height == DEV * 86_400
    assert df["date"].unique().sort().to_list() == study.dev_days
    for c in ["ret_1s", "ret_30s", "ret_30s_skip1", "flow_1s", "flow_60s", "basis_z", "large_rev"]:
        assert c in df.columns
    assert df.filter(pl.col("date") == START)["large_rev"].null_count() == 86_400
    assert df["ret_30s"].tail(30).null_count() == 30  # no label peeks past the last dev day

    cmd_eval(study, args)
    ic = pl.read_csv(res / "dev_ic.csv")
    # 4 flow + basis_z + large_rev + ridge on each market, x 2 horizons x 2 labels
    assert ic.height == (7 + 7) * 2 * 2
    assert "sign:basis_z" in ic.filter(pl.col("market") == "spot")["model"].to_list()
    assert set(ic["n_days"].to_list()) <= {2}
    assert (res / "dev_ic_by_vol.csv").exists()
    ll = pl.read_csv(res / "lead_lag.csv")
    assert ll.height == 21 and ll["corr"].is_finite().all()  # one symbol x lags -10..10

    cmd_search(study, args)
    strat = pl.read_csv(res / "dev_strategy.csv")
    assert strat.height == 2 * 2 * 3  # markets x horizons x quantiles
    assert (strat["n_days"] == 1).all()  # first test day has no history for a threshold
    assert (strat["mean_net_bps"] <= strat["mean_gross_bps"]).all()
    dsr = pl.read_csv(res / "dev_dsr.csv")
    assert dsr["n_trials"].to_list() == [12, 12]
    assert pl.read_csv(res / "runs.csv").height == 12
    assert pl.read_csv(res / "dev_break_even.csv").height == 12

    cmd_report(study, args)
    assert (res / "summary.md").read_text().startswith("# Results summary")
    for fig in ("dev_ic_by_horizon", "dev_hypotheses", "ic_timeline", "lead_lag", "dev_break_even"):
        assert (res / "figures" / f"{fig}.png").exists()


def test_holdout_refused_while_locked(study, tmp_path, monkeypatch):
    monkeypatch.delenv(config.HOLDOUT_ENV, raising=False)
    with pytest.raises(HoldoutLocked):
        cmd_holdout(study, Namespace(segment="holdout", results=tmp_path / "r"))


def test_holdout_run_scores_only_holdout_days(study, tmp_path, monkeypatch):
    res = tmp_path / "results"
    args = Namespace(segment="dev", results=res)
    cmd_features(study, args)
    cmd_eval(study, args)
    cmd_search(study, args)

    monkeypatch.setenv(config.HOLDOUT_ENV, "1")
    monkeypatch.setattr(config, "prereg_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", lambda repo=None: None)
    cmd_holdout(study, Namespace(segment="holdout", results=res))
    ic = pl.read_csv(res / "holdout_ic.csv")
    assert ic.height > 0 and set(ic["n_days"].to_list()) == {1}
    daily = pl.read_csv(res / "holdout_daily_ic.csv", try_parse_dates=True)
    assert daily["date"].unique().to_list() == [dt.date(2026, 11, 5)]
    hs = pl.read_csv(res / "holdout_strategy.csv")
    assert hs.height == 1 and hs["n_days"][0] == 1  # dev history supplies the threshold
    assert set(pl.read_csv(res / "lead_lag.csv")["segment"]) == {"dev", "holdout"}
    summary = (res / "summary.md").read_text()
    assert "Development vs holdout verdicts" in summary
    for fig in ("holdout_hypotheses", "dev_vs_holdout_ic", "holdout_frozen_variant_pnl"):
        assert (res / "figures" / f"{fig}.png").exists()
