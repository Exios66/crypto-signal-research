"""Phase 2 end to end on synthetic Parquet, the phase-1 equivalence at pipeline level, the
budget, selection on development rows only, the paired test, and the locks."""

import datetime as dt
import json
from argparse import Namespace

import numpy as np
import polars as pl
import pytest

from csr import config, phase2, runs
from csr.config import HoldoutLocked, Phase2Locked, Study
from csr.data import load_features, load_trades
from csr.pipeline import cmd_eval, cmd_features, cmd_holdout, cmd_phase2, cmd_phase2_forward, cmd_search
from tests.test_pipeline_smoke import make_study

H = [1, 30]   # the smoke study's horizons stand in for 60 and 300 s


@pytest.fixture
def study(tmp_path, monkeypatch) -> Study:
    return make_study(tmp_path, monkeypatch)


def small_p2() -> dict:
    p2 = config.load_phase2()
    n = 1 * len(H) * 3 * 3 * 2 * 2
    return {**p2, "signal": {**p2["signal"], "horizons_s": H},
            "grid": {**p2["grid"], "symbols": ["BTCUSDT"], "variant_budget": n},
            # one scored development day in the synthetic study: every Sharpe is NaN (and is
            # never selected), so the plumbing is exercised with a metric defined on one day
            "selection": {**p2["selection"], "min_trades": 1, "metric": "mean_net_bps"},
            "evaluation": {**p2["evaluation"], "bootstrap_reps": 500,
                           "baseline": {**p2["evaluation"]["baseline"], "horizon_s": 30}}}


def freeze(monkeypatch, study=None):
    """As if prereg-v2 were tagged on the working tree's phase-2 config, and prereg-v1 on the
    study config the test runs on (``study``; default configs/study.toml)."""
    tagged_study = study.raw if study is not None else Study.load().raw

    def _tagged(repo=None, tag=None, path="configs/study.toml"):
        return config.load_phase2() if path.endswith("phase2.toml") else tagged_study
    monkeypatch.setattr(config, "prereg2_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", _tagged)
    monkeypatch.setattr(config, "working_study_config", lambda: tagged_study)


def unlock(monkeypatch, study=None):
    freeze(monkeypatch, study)
    monkeypatch.setenv(config.HOLDOUT_ENV, "1")
    monkeypatch.setattr(config, "prereg_tag_exists", lambda repo=None: True)


def test_registered_grid_is_144_variants_with_the_baseline_among_them():
    p2 = config.load_phase2()
    grid = phase2.variant_grid(p2)
    assert len(grid) == 144 == p2["grid"]["variant_budget"]
    assert len({phase2.variant_key(p2, v) for v in grid}) == 144
    assert p2["evaluation"]["baseline"] in grid


def test_quote_inputs_and_calm_limit(study, monkeypatch):
    freeze(monkeypatch, study)
    cmd_features(study, Namespace(segment="dev"))
    p2 = small_p2()
    phase2.build_inputs(study, p2, "dev", study.dev_days)
    df = pl.read_parquet(phase2.inputs_path("dev", "BTCUSDT"))
    assert df.height == len(study.dev_days) * 86_400
    first = df.filter(pl.col("date") == study.dev_days[0])
    assert first["calm_limit"].null_count() == 86_400 and not first["calm"].any()
    # day 2's limit is the median of day 1's rolling 300 s trade count
    tr = load_trades("futures", "BTCUSDT", study.dev_days[:1], study)
    sec = tr.with_columns(pl.col("ts").dt.truncate("1s")).group_by("ts").len()
    day1 = df.filter(pl.col("date") == study.dev_days[0]).select("ts").join(
        sec, on="ts", how="left").sort("ts")["len"].fill_null(0)
    want = float(np.median(day1.rolling_sum(300, min_samples=1).to_numpy()))
    assert df.filter(pl.col("date") == study.dev_days[1])["calm_limit"][0] == want


def test_phase2_dev_holdout_end_to_end(study, tmp_path, monkeypatch):
    res = tmp_path / "results"
    args = Namespace(segment="dev", results=res)
    cmd_features(study, args)
    cmd_eval(study, args)
    cmd_search(study, args)          # phase 1, for the equivalence check and N = 204
    p2 = small_p2()
    # every step refuses, not just the CLI (and whether or not this clone has the real tag)
    monkeypatch.setattr(config, "prereg2_tag_exists", lambda repo=None: False)
    with pytest.raises(Phase2Locked, match="prereg-v2"):
        phase2.build_inputs(study, p2, "dev", study.dev_days)
    freeze(monkeypatch, study)
    phase2.build_inputs(study, p2, "dev", study.dev_days)
    sel = phase2.search(study, p2, res)

    out = res / "phase2"
    variants = pl.read_csv(out / "dev_variants.csv")
    assert variants.height == 72
    assert runs.n_variants(out / "phase2_runs.csv") == 72
    assert sel["dsr_n144"]["n_trials"] == 72
    assert sel["dsr_n204"]["n_trials"] == 72 + 12 and sel["dsr_n204"]["phase1_variants"] == 12
    assert sel["dev"]["trades"] >= 1

    # taker / fixed / none is the phase-1 strategy, day by day, bit for bit
    p1 = pl.read_csv(res / "dev_strategy_daily.csv", try_parse_dates=True).filter(
        pl.col("market") == "futures")
    p2d = pl.read_csv(out / "dev_daily.csv", try_parse_dates=True).filter(
        (pl.col("execution") == "taker") & (pl.col("exit") == "fixed") & (pl.col("filter") == "none"))
    j = p1.join(p2d, on=["symbol", "horizon_s", "quantile", "date"], suffix="_p2")
    assert j.height == p1.filter(pl.col("quantile").is_in([0.99, 0.999])).height > 0
    for a, b in (("gross", "gross_p2"), ("net", "net_p2"), ("net_2x", "net_2x_p2"),
                 ("n_trades", "n_trades_p2"), ("turnover", "taker_notional")):
        assert (j[a] == j[b]).all(), a

    # every sensitivity is at least as costly as gross; maker variants pay no half spread
    d = pl.read_csv(out / "dev_daily.csv")
    assert (d["net"] <= d["gross"] + 1e-15).all() and (d["net_2x"] <= d["net"] + 1e-15).all()
    assert (d.filter(pl.col("execution") == "taker")["maker_notional"] == 0).all()

    # holdout predictions cannot leak into thresholds while the holdout is locked
    monkeypatch.delenv(config.HOLDOUT_ENV, raising=False)
    with pytest.raises(HoldoutLocked):
        phase2.run_grid(study, p2, "dev", phase2.variant_grid(p2)[:1], history_segments=("holdout",))

    # holdout: phase-1 holdout run first (features + predictions), then phase 2
    unlock(monkeypatch, study)
    cmd_holdout(study, Namespace(segment="holdout", results=res))
    phase2.build_inputs(study, p2, "holdout", study.holdout_days)
    # a selection edited to another logged variant is refused before anything is evaluated
    sel_path = out / "selection.json"
    good = sel_path.read_text()
    other = next(v for v in phase2.variant_grid(p2) if phase2.variant_key(p2, v) != sel["selected_key"])
    sel_path.write_text(json.dumps({**sel, "selected": other,
                                    "selected_key": phase2.variant_key(p2, other)}))
    with pytest.raises(ValueError, match="development winner"):
        phase2.holdout(study, p2, res)
    assert not (out / phase2.LOCK).exists() and not (out / "holdout_daily.csv").exists()
    sel_path.write_text(good)
    test = phase2.holdout(study, p2, res)
    assert json.loads((out / phase2.LOCK).read_text())["selected_key"] == sel["selected_key"]
    with pytest.raises(phase2.SelectionFrozen, match="runs once"):
        phase2.holdout(study, p2, res)
    hv = pl.read_csv(out / "holdout_variants.csv")
    assert hv.height == 72 and set(hv["segment"]) == {"holdout"}
    assert test["n_days"] == 1 and len(test["diff_ci_bps"]) == 2
    assert isinstance(test["demonstrably_better"], bool)
    phase2.write_summary(res)
    text = (out / "summary.md").read_text()
    for s in ("Selection (development days only)", "Holdout test", "Binance Vision"):
        assert s in text
    with pytest.raises(phase2.SelectionFrozen):   # no re-selection after seeing the holdout
        phase2.search(study, p2, res)


def test_selection_refuses_non_development_rows():
    s = pl.DataFrame({"segment": ["holdout"], "trades": [100], "sharpe_net": [1.0]})
    with pytest.raises(ValueError, match="development rows only"):
        phase2.select(small_p2(), s, pl.DataFrame(), config.REPO_ROOT / "nope.csv")


def test_budget_refuses_the_145th_variant(tmp_path):
    p2 = config.load_phase2()
    path = tmp_path / "phase2_runs.csv"
    for v in phase2.variant_grid(p2):
        runs.log_run({"segment": "dev", "variant": phase2.variant_key(p2, v)}, path, budget=144)
    with pytest.raises(runs.BudgetExceeded):
        runs.log_run({"segment": "dev", "variant": "one-more"}, path, budget=144)


def test_paired_test_on_known_differences():
    p2 = small_p2()
    base, sel = p2["evaluation"]["baseline"], {**p2["evaluation"]["baseline"], "execution": "maker_entry"}
    days = [dt.date(2026, 11, 1) + dt.timedelta(days=i) for i in range(20)]
    rows = []
    for i, d in enumerate(days):
        common = {"segment": "holdout", "date": d, "n_trades": 5, "unfilled_entries": 0,
                  "maker_fee": 2e-4, "taker_fee": 5e-4, "half_spread": 1e-6}
        rows.append({**common, **base, "net": -0.004, "gross": 0.001, "maker_notional": 0.0,
                     "taker_notional": 10.0})
        rows.append({**common, **sel, "net": -0.004 + 0.001 + 1e-4 * (i % 3),
                     "gross": 0.002, "maker_notional": 5.0, "taker_notional": 5.0})
    daily = pl.DataFrame(rows).with_columns(**{c: pl.lit(0.0) for c in (
        "net_bnb", "net_2x", "net_alt_fill")})
    selection = {"selected": sel, "baseline": base, "selected_key": phase2.variant_key(p2, sel),
                 "baseline_key": phase2.variant_key(p2, base)}
    t = phase2.paired_test(p2, daily, selection)
    # 10 bp every day, plus 1 bp x (i mod 3): 7 zeros, 7 ones, 6 twos over 20 days
    assert t["mean_diff_bps"] == pytest.approx(10 + (7 * 1 + 6 * 2) / 20)
    assert t["diff_ci_bps"][0] > 0
    assert t["cover_selected"] > t["cover_baseline"]
    assert t["demonstrably_better"] and not t["profitable"]


def test_phase2_refused_before_prereg_v2(study, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "prereg2_tag_exists", lambda repo=None: False)
    with pytest.raises(Phase2Locked, match="prereg-v2"):
        cmd_phase2(study, Namespace(segment="dev", results=tmp_path / "r"))


def test_forward_days_locked(study, tmp_path, monkeypatch):
    unlock(monkeypatch, study)
    monkeypatch.delenv(config.FORWARD_ENV, raising=False)
    with pytest.raises(Phase2Locked, match=config.FORWARD_ENV):
        cmd_phase2_forward(study, Namespace(segment="forward", results=tmp_path / "r"))
    fwd = config.forward_days(config.load_phase2())
    assert fwd[0] == dt.date(2026, 12, 6) and len(fwd) == 30
    with pytest.raises(Phase2Locked):   # the loader guard, whatever the caller
        load_trades("futures", "BTCUSDT", [fwd[3]], study)
    monkeypatch.setenv(config.FORWARD_ENV, "1")
    monkeypatch.setattr(config, "prereg2_tag_exists", lambda repo=None: False)
    with pytest.raises(Phase2Locked, match="prereg-v2"):
        load_trades("futures", "BTCUSDT", [fwd[3]], study)


def test_forward_lock_cannot_be_moved_by_editing_the_config(study, monkeypatch):
    p2 = config.load_phase2()
    later = {**p2, "forward": {**p2["forward"], "start": "2027-02-01"}}
    monkeypatch.setattr(config, "load_phase2", lambda path=None: later)
    config.canonical_forward_start.cache_clear()
    try:
        assert config.is_forward_day(dt.date(2026, 12, 6))
        with pytest.raises(Phase2Locked):
            load_trades("futures", "BTCUSDT", [dt.date(2026, 12, 10)], study)
    finally:
        config.canonical_forward_start.cache_clear()


def test_derived_forward_tables_need_the_forward_lock(monkeypatch):
    unlock(monkeypatch)
    monkeypatch.delenv(config.FORWARD_ENV, raising=False)
    with pytest.raises(Phase2Locked, match=config.FORWARD_ENV):
        load_features("forward", "BTCUSDT", "futures")
    with pytest.raises(Phase2Locked, match=config.FORWARD_ENV):
        phase2.guard(None, "dev", "forward")


def _summary(rows):
    return pl.DataFrame(rows).with_columns(pl.lit("dev").alias("segment"))


def test_selection_never_picks_an_undefined_sharpe():
    p2 = {**small_p2(), "selection": config.load_phase2()["selection"] | {"min_trades": 1}}
    base = {k: v for k, v in p2["evaluation"]["baseline"].items()}
    s = _summary([{**base, "execution": "maker_entry", "trades": 50, "sharpe_net": float("nan")},
                  {**base, "trades": 50, "sharpe_net": 0.3},
                  {**base, "execution": "maker_both", "trades": 0, "sharpe_net": 9.0}])
    assert phase2._winner(p2, s)["sharpe_net"] == 0.3
    with pytest.raises(ValueError, match="finite"):
        phase2._winner(p2, s.filter(pl.col("sharpe_net") != 0.3))


@pytest.mark.parametrize("seen", phase2._EVALUATED)
def test_search_refuses_once_any_evaluation_has_started(study, tmp_path, monkeypatch, seen):
    freeze(monkeypatch, study)
    out = tmp_path / "phase2"
    out.mkdir()
    (out / seen).write_text("{}")
    with pytest.raises(phase2.SelectionFrozen):
        phase2.search(study, small_p2(), tmp_path)


def test_lock_lets_a_retry_through_only_with_the_same_selection(tmp_path):
    sel = {"selected_key": "a", "baseline_key": "b"}
    phase2._lock(tmp_path, sel, "holdout")
    phase2._lock(tmp_path, sel, "forward")          # same selection: allowed
    with pytest.raises(phase2.SelectionFrozen, match="frozen by holdout"):
        phase2._lock(tmp_path, {**sel, "selected_key": "c"}, "forward")


def test_unreadable_tagged_config_refuses_phase2(monkeypatch):
    monkeypatch.setattr(config, "prereg2_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", lambda *a, **k: None)
    with pytest.raises(Phase2Locked, match="cannot be read"):
        config.assert_phase2_frozen()


def test_phase2_applies_the_phase1_window_freeze(monkeypatch):
    """Phase 2 trades phase 1's predictions: a changed study.toml window refuses it."""
    import tomllib
    with open(config.DEFAULT_CONFIG, "rb") as f:
        study_cfg = tomllib.load(f)
    moved = {**study_cfg, "window": {**study_cfg["window"], "start": "2020-01-01"}}
    monkeypatch.setattr(config, "prereg2_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", lambda repo=None, tag=None, path="configs/study.toml":
                        config.load_phase2() if path.endswith("phase2.toml") else moved)
    with pytest.raises(Phase2Locked, match=r"\[window\] differs"):
        config.assert_phase2_frozen(Study(study_cfg))
    monkeypatch.setattr(config, "tagged_config", lambda repo=None, tag=None, path="configs/study.toml":
                        config.load_phase2() if path.endswith("phase2.toml") else study_cfg)
    config.assert_phase2_frozen(Study(study_cfg))


@pytest.mark.parametrize(("step", "cmd", "done"), [
    ("search", "cmd_phase2", "selection.lock"),
    ("holdout", "cmd_phase2_holdout", "holdout_test.json"),
    ("forward", "cmd_phase2_forward", "forward_test.json"),
])
def test_closed_steps_refuse_before_rebuilding_anything(monkeypatch, tmp_path, step, cmd, done):
    import csr.pipeline as pipeline
    unlock(monkeypatch)
    monkeypatch.setenv(config.FORWARD_ENV, "1")
    (tmp_path / "phase2").mkdir()
    (tmp_path / "phase2" / done).write_text("{}")

    def rebuilt(*a, **k):
        raise AssertionError("inputs rebuilt after the step closed")
    for name in ("cmd_data", "build_features"):
        monkeypatch.setattr(pipeline, name, rebuilt)
    monkeypatch.setattr(pipeline.evaluate, "run", rebuilt)
    monkeypatch.setattr(pipeline.phase2, "build_inputs", rebuilt)
    with pytest.raises(phase2.SelectionFrozen):
        getattr(pipeline, cmd)(Study.load(), Namespace(segment=step, results=tmp_path))


@pytest.mark.parametrize("section", config.SIGNAL_SECTIONS)
def test_phase2_refuses_a_changed_signal_section(monkeypatch, section):
    """Phase 2 trades phase 1's predictions unchanged: any section that makes them is fixed."""
    import tomllib
    with open(config.DEFAULT_CONFIG, "rb") as f:
        study_cfg = tomllib.load(f)
    moved = {**study_cfg, section: {"changed": True}}
    monkeypatch.setattr(config, "prereg2_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", lambda repo=None, tag=None, path="configs/study.toml":
                        config.load_phase2() if path.endswith("phase2.toml") else moved)
    with pytest.raises(Phase2Locked, match=rf"\[{section}\] differs"):
        config.assert_phase2_frozen(Study(study_cfg))
    other = {**study_cfg, "metrics": {"changed": True}}     # not a signal section: logged only
    monkeypatch.setattr(config, "tagged_config", lambda repo=None, tag=None, path="configs/study.toml":
                        config.load_phase2() if path.endswith("phase2.toml") else other)
    config.assert_phase2_frozen(Study(study_cfg))


@pytest.mark.parametrize(("cmd", "step"), [("cmd_phase2_holdout", "holdout"),
                                           ("cmd_phase2_forward", "forward")])
def test_interrupted_run_has_already_frozen_the_selection(monkeypatch, tmp_path, cmd, step):
    """The lock is written before the step builds or evaluates anything for its days, so a
    run that stops part way (here: at its first data step) still ends the search."""
    import csr.pipeline as pipeline
    unlock(monkeypatch)
    monkeypatch.setenv(config.FORWARD_ENV, "1")
    out = tmp_path / "phase2"
    out.mkdir()
    (out / "selection.json").write_text(json.dumps({"selected_key": "A", "baseline_key": "B"}))
    monkeypatch.setattr(phase2, "_check_selection", lambda p2, out, sel: None)

    def interrupted(*a, **k):
        raise KeyboardInterrupt
    for name in ("cmd_data", "build_features"):
        monkeypatch.setattr(pipeline, name, interrupted)
    monkeypatch.setattr(pipeline.evaluate, "run", interrupted)
    monkeypatch.setattr(pipeline.phase2, "build_inputs", interrupted)
    with pytest.raises(KeyboardInterrupt):
        getattr(pipeline, cmd)(Study.load(), Namespace(segment=step, results=tmp_path))
    assert json.loads((out / phase2.LOCK).read_text())["locked_by"] == step
    with pytest.raises(phase2.SelectionFrozen):
        phase2.assert_open(tmp_path, "search")


def test_winner_recomputed_from_disk_survives_a_near_tie(tmp_path):
    """dev_variants.csv is written losslessly, so the holdout check recomputes the same
    winner as the search even when two Sharpes differ below the 8th decimal."""
    p2 = config.load_phase2()
    a, b = phase2.variant_grid(p2)[:2]
    summary = pl.DataFrame([{**a, "segment": "dev", "trades": 50, "sharpe_net": 0.1234567891},
                            {**b, "segment": "dev", "trades": 50, "sharpe_net": 0.1234567894}])
    phase2._write(summary, tmp_path / "dev_variants.csv", lossless=True)
    back = pl.read_csv(tmp_path / "dev_variants.csv")
    assert back["sharpe_net"].to_list() == summary["sharpe_net"].to_list()
    win = phase2.variant_key(p2, phase2._winner(p2, summary))
    assert win == phase2.variant_key(p2, b)
    assert phase2.variant_key(p2, phase2._winner(p2, back)) == win
    # an exact tie is broken by variant key, whatever the row order
    tie = summary.with_columns(pl.lit(0.5).alias("sharpe_net"))
    assert (phase2.variant_key(p2, phase2._winner(p2, tie))
            == phase2.variant_key(p2, phase2._winner(p2, tie.reverse()))
            == min(phase2.variant_key(p2, a), phase2.variant_key(p2, b)))


def test_phase2_checks_the_study_it_runs_on(monkeypatch):
    """An alternate study file (``--config``) with a changed signal section is refused even
    though configs/study.toml itself is unchanged; one with the same signal sections runs."""
    freeze(monkeypatch)                                   # prereg-v1 = configs/study.toml
    base = Study.load().raw
    with pytest.raises(Phase2Locked, match=r"\[models\] differs"):
        config.assert_phase2_frozen(Study({**base, "models": {**base["models"], "ridge_alpha": 10.0}}))
    config.assert_phase2_frozen(Study({**base, "metrics": {**base["metrics"], "seed": 1}}))
    with pytest.raises(Phase2Locked, match=r"\[models\] differs"):     # every phase-2 step
        phase2.guard(Study({**base, "models": {**base["models"], "ridge_alpha": 10.0}}), "dev")


def test_phase2_needs_a_readable_prereg_v1_study_config(monkeypatch):
    monkeypatch.setattr(config, "prereg2_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", lambda repo=None, tag=None, path="configs/study.toml":
                        config.load_phase2() if path.endswith("phase2.toml") else None)
    with pytest.raises(Phase2Locked, match="prereg-v1"):
        config.assert_phase2_frozen(Study.load())
    config.assert_phase2_frozen()      # the data loaders' guard checks the phase-2 config only
