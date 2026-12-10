"""End to end on synthetic Parquet: every pipeline step runs, holdout path included,
and the pipeline's own feature build does not read the future."""

import datetime as dt
import json
from argparse import Namespace

import numpy as np
import polars as pl
import pytest

from csr import config
from csr.config import Study
from csr.data import feature_path
from csr.pipeline import (
    build_market,
    cmd_costs,
    cmd_eval,
    cmd_features,
    cmd_report,
    cmd_robustness,
    cmd_search,
)
from qdata.paths import partition_dir
from tests.conftest import make_trades

START = dt.date(2026, 11, 1)
N_DAYS = 6


def _write_partitions(tr: pl.DataFrame, market: str, symbol: str = "BTCUSDT") -> None:
    for (d,), part in tr.group_by(pl.col("ts").dt.date(), maintain_order=True):
        out = partition_dir("aggTrades", market, symbol, d)
        out.mkdir(parents=True, exist_ok=True)
        part.write_parquet(out / "part-0.parquet")


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setenv("QDATA_ROOT", str(tmp_path / "qd"))
    monkeypatch.setattr("csr.runs.RUNS_CSV", tmp_path / "results" / "runs.csv")
    cfg = Study.load().raw
    cfg = {**cfg,
           "window": {"start": "2026-11-01", "end": "2026-11-06", "dev_days": 5, "holdout_days": 1},
           "data": {**cfg["data"], "symbols": ["BTCUSDT"]},
           "labels": {"horizons_s": [1, 30]},
           "cv": {"min_train_days": 2, "embargo_s": 300},
           "metrics": {**cfg["metrics"], "bootstrap_reps": 200},
           "costs": {**cfg["costs"], "half_spread_bps": {"spot_BTCUSDT": 0.5,
                                                         "futures_BTCUSDT": 0.5}},
           "search": {"variant_budget": 60, "grid": {"models": ["ridge:all", "sign:flow_5s"],
                                                     "horizons_s": [1, 30], "quantiles": [0.99]}}}
    for mkt, seed in (("spot", 1), ("futures", 2)):
        _write_partitions(make_trades(N_DAYS, 4000, seed=seed, start=START), mkt)
    return Study(cfg)


def test_dev_pipeline(study, tmp_path, monkeypatch):
    res = tmp_path / "results"
    cmd_features(study, Namespace(segment="dev"))
    df = pl.read_parquet(feature_path("dev", "BTCUSDT", "futures"))
    assert df.height == 5 * 86_400
    assert df["date"].unique().sort().to_list() == study.dev_days
    for c in ["ret_1s", "ret_30s", "ret_30s_skip1", "flow_1s", "flow_60s", "basis_z", "large_rev",
              "stale"]:
        assert c in df.columns
    assert df.filter(pl.col("date") == START)["large_rev"].null_count() == 86_400
    # labels at the end of the last dev day stay null: no peeking into the holdout
    assert df["ret_30s"].tail(30).null_count() == 30
    # price carries across midnight: no null `last` after the first trade
    assert df.filter(pl.col("date") > START)["last"].null_count() == 0

    cmd_costs(study, Namespace(results=res))
    assert pl.read_csv(res / "half_spread.csv").height == 2

    cmd_eval(study, Namespace(segment="dev", results=res))
    ic = pl.read_csv(res / "dev_ic.csv")
    # futures: 6 sign + 6 ols + ridge; spot: no basis sign model -> 12; x 2 horizons
    assert ic.height == 2 * (13 + 12)
    assert "sign:basis_z" not in ic.filter(pl.col("market") == "spot")["model"].to_list()
    assert set(ic["n_days"].to_list()) <= {3}

    # resuming from saved predictions reproduces the table without refitting
    with monkeypatch.context() as m:
        m.setattr("csr.evaluate.predict_one",
                  lambda *a, **k: pytest.fail("refit despite saved predictions"))
        cmd_eval(study, Namespace(segment="dev", results=res, reuse_preds=True))
    assert pl.read_csv(res / "dev_ic.csv").equals(ic)

    cmd_search(study, Namespace(segment="dev", results=res))
    s = pl.read_csv(res / "dev_search.csv")
    assert s.height == 2 * 2 * 1 * 2  # models x horizons x quantiles x markets
    assert (s["n_days"] == 2).all()   # first test day has no threshold history
    assert (s["mean_net"] <= s["mean_gross"] + 1e-15).all()
    dsr = json.loads((res / "dev_dsr.json").read_text())
    assert dsr["n_variants"] == 8
    assert dsr["dsr"] is None or np.isnan(dsr["dsr"])  # 2 trading days: too few for a DSR

    cmd_robustness(study, Namespace(results=res))
    for f in ("robustness_vol_tercile.csv", "robustness_groups.csv", "robustness_bounce.csv"):
        assert pl.read_csv(res / f).height > 0

    figs = tmp_path / "figures"
    cmd_report(study, Namespace(results=res, figures=figs))
    assert {p.name for p in figs.iterdir()} == {"ic_by_horizon.png", "dev_ic_by_day.png",
                                                "gross_vs_net.png", "sharpe_deflation.png"}
    text = (res / "SUMMARY.md").read_text()
    for heading in ("Pre-registered sign models", "Ridge", "Strategy search", "Deflated Sharpe",
                    "Bid-ask bounce", "volatility tercile", "Binance Vision"):
        assert heading in text


def test_holdout_path_trains_on_dev_and_tests_on_holdout(study, tmp_path, monkeypatch):
    res = tmp_path / "results"
    cmd_features(study, Namespace(segment="dev"))
    cmd_eval(study, Namespace(segment="dev", results=res))
    cmd_search(study, Namespace(segment="dev", results=res))
    with pytest.raises(config.HoldoutLocked):
        cmd_features(study, Namespace(segment="holdout"))

    # Pretend this toy study's window is the frozen, canonical one.
    monkeypatch.setenv(config.HOLDOUT_ENV, "1")
    monkeypatch.setattr(config, "prereg_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", lambda repo=None: study.raw)
    monkeypatch.setattr(config, "CANONICAL_WINDOW", study.raw["window"])
    cfg = tmp_path / "study.toml"
    cfg.write_text('[window]\nstart = "2026-11-01"\nend = "2026-11-06"\n'
                   "dev_days = 5\nholdout_days = 1\n")
    monkeypatch.setattr(config, "DEFAULT_CONFIG", cfg)
    config.canonical_holdout_days.cache_clear()
    cmd_features(study, Namespace(segment="holdout"))
    cmd_eval(study, Namespace(segment="holdout", results=res))
    ic = pl.read_csv(res / "holdout_ic.csv")
    assert (ic["n_days"] == 1).all()
    assert ic.filter(pl.col("model") == "ridge:all")["mean_ic"].is_not_nan().all()
    daily = pl.read_csv(res / "holdout_daily_ic.csv", try_parse_dates=True)
    assert daily["date"].unique().to_list() == study.holdout_days
    cmd_search(study, Namespace(segment="holdout", results=res))
    out = json.loads((res / "holdout_strategy.json").read_text())
    assert out["n_days"] == 1  # thresholds come from development history
    config.canonical_holdout_days.cache_clear()


def test_pipeline_features_do_not_read_the_future(study):
    """Scramble every trade after a cut; feature rows before the cut must not move."""
    days = study.dev_days
    full = build_market(study, "futures", "BTCUSDT", days, None)
    cut = dt.datetime.combine(days[2], dt.time(13), dt.UTC)
    for d in days[2:]:
        f = partition_dir("aggTrades", "futures", "BTCUSDT", d) / "part-0.parquet"
        tr = pl.read_parquet(f)
        late = pl.col("ts") >= cut
        tr.with_columns(
            pl.when(late).then(pl.col("price") * 2).otherwise(pl.col("price")).alias("price"),
            pl.when(late).then(pl.col("quantity") * 50).otherwise(pl.col("quantity")).alias("quantity"),
            pl.when(late).then(-pl.col("side")).otherwise(pl.col("side")).alias("side"),
        ).write_parquet(f)
    scrambled = build_market(study, "futures", "BTCUSDT", days, None)
    feats = ["flow_1s", "flow_5s", "flow_30s", "flow_60s", "large_rev", "last", "stale"]
    past = pl.col("ts") < cut
    a, b = full.filter(past), scrambled.filter(past)
    for c in feats:
        np.testing.assert_array_equal(a[c].to_numpy(), b[c].to_numpy(), err_msg=c)
    assert not full.filter(~past)["large_rev"].equals(scrambled.filter(~past)["large_rev"])
