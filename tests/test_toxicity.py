"""Toxicity playground: day guard, fill rule, markout signs, VPIN, no look-ahead, end to end."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from csr.config import Study
from csr.playground import PlaygroundDayRefused, assert_pre_window
from csr.playground import toxicity as tox
from qdata.paths import partition_dir
from tests.conftest import make_trades

D0 = dt.date(2026, 9, 6)
T0 = dt.datetime(2026, 9, 6, tzinfo=dt.UTC)


def _sec(last, bid, ask, min_sell, max_buy, stale=None, **ind):
    n = len(last)
    df = pl.DataFrame({
        "ts": pl.datetime_range(T0, T0 + dt.timedelta(seconds=n - 1), "1s", time_unit="ns",
                                time_zone="UTC", eager=True),
        "date": [D0] * n,
        "last": np.asarray(last, float), "bid": np.asarray(bid, float), "ask": np.asarray(ask, float),
        "min_sell": pl.Series(min_sell, dtype=pl.Float64), "max_buy": pl.Series(max_buy, dtype=pl.Float64),
        "stale": stale if stale is not None else [False] * n,
    })
    cols = {c: ind.get(c, np.zeros(n)) for c in tox.INDICATORS}
    return df.with_columns(*[pl.Series(c, np.asarray(v, float)) for c, v in cols.items()])


def test_day_guard_refuses_study_window():
    study = Study.load()
    assert_pre_window([dt.date(2026, 10, 6)], study)
    with pytest.raises(PlaygroundDayRefused):
        assert_pre_window([dt.date(2026, 10, 5), study.days[0]], study)
    with pytest.raises(PlaygroundDayRefused):
        tox.second_table(study, "BTCUSDT", [dt.date(2026, 12, 6)])


def test_fill_rule_and_markout_signs():
    n = 302                            # the buy at 1 has a 300 s markout, the sell at 3 does not
    last = np.full(n, 100.0)
    last[2:] = 99.0                    # price falls after the buy fill at second 1
    bid = np.full(n, 100.0)
    ask = np.full(n, 101.0)
    min_sell = [None] * n
    max_buy = [None] * n
    min_sell[1] = 99.5                 # trades through the bid posted at end of second 0
    min_sell[5] = 100.0                # touches but does not trade through: no fill
    max_buy[3] = 101.5                 # sell posted at 101 fills in second 3
    flow = np.zeros(n)
    flow[0] = 0.4                      # upward pressure before the buy fill
    ev = tox.fill_events(_sec(last, bid, ask, min_sell, max_buy, flow_5s=flow))
    assert ev.height == 2
    buy = ev.filter(pl.col("side") == 1).row(0, named=True)
    sell = ev.filter(pl.col("side") == -1).row(0, named=True)
    assert buy["price"] == 100.0 and sell["price"] == 101.0
    assert buy["m_0s"] == pytest.approx(0.0)                       # last at fill second = 100
    assert buy["m_5s"] == pytest.approx((99 / 100 - 1) * 1e4)      # buyer loses: -100 bp
    assert sell["m_5s"] == pytest.approx(-(99 / 101 - 1) * 1e4)    # seller gains
    assert buy["flow_5s"] == pytest.approx(-0.4)                   # oriented: up-flow is good for a buy
    assert np.isfinite(buy["m_300s"]) and sell["m_300s"] is None


def test_markout_null_across_stale_bar():
    n = 50
    stale = [False] * n
    stale[10] = True
    ms = [None] * n
    ms[2] = 99.0
    ev = tox.fill_events(_sec(np.full(n, 100.0), np.full(n, 100.0), np.full(n, 101.0), ms,
                              [None] * n, stale=stale))
    r = ev.row(0, named=True)
    assert r["m_5s"] == pytest.approx(0.0)
    assert r["m_30s"] is None                      # null, so polars means skip it


def test_vpin_uses_completed_buckets_only():
    n = 200
    df = pl.DataFrame({"volume": np.full(n, 1.0), "buy_vol": np.full(n, 1.0),
                       "sell_vol": np.zeros(n), "prev_vol_day": np.full(n, 50.0 * 2)})
    v = tox.vpin(df, n_buckets=50)          # bucket = 2 units = 2 bars, all buys
    assert np.isnan(v[:99]).all()           # 50 buckets complete only from bar 99 on (cum 100)
    assert v[99:] == pytest.approx(1.0)


def test_vpin_ignores_flow_before_a_bucket_size_exists():
    """The warm-up day has no previous-day volume; its (all-sell) flow must not enter the
    first buckets of the next day (all buys)."""
    n = 200
    df = pl.DataFrame({"volume": np.full(2 * n, 1.0),
                       "buy_vol": np.r_[np.zeros(n), np.ones(n)],
                       "sell_vol": np.r_[np.ones(n), np.zeros(n)],
                       "prev_vol_day": np.r_[np.full(n, np.nan), np.full(n, 100.0)]})
    v = tox.vpin(df, n_buckets=50)
    assert np.isnan(v[:n]).all()
    assert v[n + 99:] == pytest.approx(1.0)


def _write_days(tmp_path, monkeypatch, n_days):
    monkeypatch.setenv("QDATA_ROOT", str(tmp_path / "qd"))
    tr = make_trades(n_days, 6000, seed=3, start=D0)
    for (d,), part in tr.group_by(pl.col("ts").dt.date(), maintain_order=True):
        out = partition_dir("aggTrades", "futures", "BTCUSDT", d)
        out.mkdir(parents=True)
        part.write_parquet(out / "part-0.parquet")
        snaps = pl.datetime_range(dt.datetime.combine(d, dt.time(), dt.UTC),
                                  dt.datetime.combine(d, dt.time(23, 59, 30), dt.UTC), "30s",
                                  time_unit="ns", time_zone="UTC", eager=True)
        rng = np.random.default_rng(d.toordinal())
        rows = [{"ts": t, "percentage": p, "depth": float(rng.uniform(1, 10)), "notional": 0.0}
                for t in snaps for p in (-1.0, -0.2, 0.2, 1.0)]
        out = partition_dir("bookDepth", "futures", "BTCUSDT", d)
        out.mkdir(parents=True)
        pl.DataFrame(rows).write_parquet(out / "part-0.parquet")
    return tr


def test_indicators_have_no_look_ahead(tmp_path, monkeypatch):
    tr = _write_days(tmp_path, monkeypatch, 2)
    days = [D0, D0 + dt.timedelta(days=1)]
    base = tox.second_table(Study.load(), "BTCUSDT", days)
    cut = dt.datetime.combine(days[1], dt.time(12), dt.UTC)
    # rewrite everything after the cut on day 2 and rebuild
    d2 = tr.filter(pl.col("ts").dt.date() == days[1])
    d2 = d2.with_columns(pl.when(pl.col("ts") >= cut).then(pl.col("price") * 1.01)
                         .otherwise(pl.col("price")).alias("price"),
                         # bigger trades later must not change which earlier trades are "large"
                         pl.when(pl.col("ts") >= cut).then(pl.col("quantity") * 100)
                         .otherwise(pl.col("quantity")).alias("quantity"),
                         pl.when(pl.col("ts") >= cut).then(-pl.col("side")).otherwise(pl.col("side"))
                         .alias("side"))
    d2.write_parquet(partition_dir("aggTrades", "futures", "BTCUSDT", days[1]) / "part-0.parquet")
    moved = tox.second_table(Study.load(), "BTCUSDT", days)
    before = pl.col("ts") < cut
    for c in tox.INDICATORS:
        a = base.filter(before)[c].to_numpy()
        b = moved.filter(before)[c].to_numpy()
        np.testing.assert_array_equal(a, b, err_msg=c)
    assert not np.array_equal(base.filter(~before)["flow_5s"].to_numpy(),
                              moved.filter(~before)["flow_5s"].to_numpy())


def test_run_end_to_end(tmp_path, monkeypatch):
    _write_days(tmp_path, monkeypatch, 8)
    days = [D0 + dt.timedelta(days=i) for i in range(8)]
    out = tmp_path / "res"
    s = tox.run(Study.load(), ["BTCUSDT"], days, out, reps=50)
    assert s["BTCUSDT_fills"] > 0
    ic = pl.read_csv(out / "indicator_ic.csv")
    assert set(ic["indicator"]) == set(tox.INDICATORS)
    assert ic["n_days"].max() == 7                       # day 1 is warm-up only
    sk = pl.read_csv(out / "skip_rule.csv")
    assert sk["test_days"].to_list() == [2] * sk.height  # days 7 and 8 after 5 training days
    assert set(sk["model"]) == set(tox.MODELS)
    assert (sk["kept_share"] > 0).all() and (sk["kept_share"] <= 1).all()
    cal = pl.read_csv(out / "score_calibration.csv")
    assert cal["decile"].unique().sort().to_list() == list(range(1, 11))
    assert s["n_variants_logged"] == len(tox.INDICATORS) * 4 + 3 * 4 * len(tox.MODELS)


def test_selection_gain_is_zero_for_a_random_score():
    """A useless score still 'gains' by skipping fills that lose money net of the fee;
    the selection gain removes that and sits at zero."""
    rng = np.random.default_rng(0)
    n_days, per = 20, 5000
    m = rng.normal(-1.0, 3.0, n_days * per)
    d = pl.DataFrame({"date": pl.Series([D0 + dt.timedelta(days=i) for i in range(n_days)]).gather(
                          np.repeat(np.arange(n_days), per)),
                      "m_30s": m, "score": rng.normal(size=m.size)}).with_columns(
        pl.lit(0.0).alias("thr_q50"), pl.lit(0.84).alias("thr_q80"), pl.lit(1.28).alias("thr_q90"))
    sk = tox.skip_rule(d, 30, reps=500).row(0, named=True)
    assert sk["gain_vs_post_always_bps"] == pytest.approx(0.5 * 3.0, abs=0.1)
    assert sk["selection_ci_lo"] < 0 < sk["selection_ci_hi"]
    # a score that knows the markout picks the bad fills
    good = tox.skip_rule(d.with_columns((-pl.col("m_30s")).alias("score")), 30, reps=500).row(0, named=True)
    assert good["selection_ci_lo"] > 0


def test_fills_without_a_score_are_posted():
    """No score (a needed feature is missing) means no skip decision: the fill is kept."""
    d = pl.DataFrame({"date": [D0] * 4, "m_30s": [-5.0, -5.0, 1.0, 1.0],
                      "score": [float("nan"), None, -1.0, 2.0]}).with_columns(
        pl.lit(0.0).alias("thr_q50"), pl.lit(0.0).alias("thr_q80"), pl.lit(0.0).alias("thr_q90"))
    r = tox.skip_rule(d, 30, reps=50).row(0, named=True)
    assert r["kept_share"] == pytest.approx(0.75)
    assert r["markout_kept_bps"] == pytest.approx((-5 - 5 + 1) / 3)


def test_flow_is_bounded_and_zero_after_quiet_spell():
    q = [0.1, 0.2, 0.7, 0.3] + [0.0] * 8
    df = pl.DataFrame({"buy_vol": q, "sell_vol": [0.0, 0.0, 0.0, 0.0] + [0.0] * 8,
                       "n_trades": [1, 1, 1, 1] + [0] * 8}).with_columns(
        pl.col("sell_vol").cast(pl.Float64))
    f = df.select(tox.flow_expr(3))["flow_3s"].to_list()
    assert f[:4] == [1.0, 1.0, 1.0, 1.0]
    assert f[-5:] == [0.0] * 5                      # window empty: exactly 0, not residual/residual
    assert all(-1.0 <= v <= 1.0 for v in f)


def test_large_trades_use_the_previous_day_threshold(tmp_path, monkeypatch):
    _write_days(tmp_path, monkeypatch, 2)
    sec = tox.second_table(Study.load(), "BTCUSDT", [D0, D0 + dt.timedelta(days=1)])
    assert sec.filter(pl.col("date") == D0)["large_30s"].null_count() == 86_400   # warm-up day
    assert sec.filter(pl.col("date") != D0)["large_30s"].null_count() == 0


def test_stale_depth_snapshot_expires(tmp_path, monkeypatch):
    _write_days(tmp_path, monkeypatch, 2)
    d1 = D0 + dt.timedelta(days=1)
    (partition_dir("bookDepth", "futures", "BTCUSDT", d1) / "part-0.parquet").unlink()
    sec = tox.second_table(Study.load(), "BTCUSDT", [D0, d1])
    day2 = sec.filter(pl.col("date") == d1)
    # the previous day's last snapshot (23:59:30) carries only up to its 2-minute age limit
    assert day2["depth_imb_1"].null_count() == 86_400 - 91       # 00:00:00 .. 00:01:30 inclusive
    assert sec.filter(pl.col("date") == D0)["depth_imb_1"].null_count() == 0


def test_training_labels_end_before_the_test_day():
    d = D0 + dt.timedelta(days=1)
    t = [dt.datetime(2026, 9, 6, 23, 59, 50, tzinfo=dt.UTC), dt.datetime(2026, 9, 6, 23, 59, 58,
                                                                        tzinfo=dt.UTC)]
    ns = pl.Series(t).dt.epoch("ns").to_numpy()
    rows = tox.training_rows(ns + 5 * 10**9, np.array([1.0, 1.0]), d)
    assert rows.tolist() == [0]        # the 23:59:58 fill's 5 s markout reads the test day


def test_short_range_writes_indicator_tables_only(tmp_path, monkeypatch):
    _write_days(tmp_path, monkeypatch, 3)
    out = tmp_path / "res"
    tox.run(Study.load(), ["BTCUSDT"], [D0 + dt.timedelta(days=i) for i in range(3)], out, reps=20)
    assert (out / "indicator_ic.csv").exists() and not (out / "skip_rule.csv").exists()
    assert (out / "figures" / "ic_forest.png").exists()


def test_figure_styles_give_every_symbol_its_own_slot():
    from csr.playground.toxicity_figures import KNOWN, SLOTS, _styles
    two_new = _styles(pl.DataFrame({"symbol": ["SOLUSDT", "XRPUSDT"]}))
    assert len({v[:2] for v in two_new.values()}) == 2
    mixed = _styles(pl.DataFrame({"symbol": ["ETHUSDT", "SOLUSDT", "XRPUSDT"]}))
    assert mixed["ETHUSDT"] == KNOWN["ETHUSDT"] and len({v[:2] for v in mixed.values()}) == 3
    with pytest.raises(ValueError, match="at most"):
        _styles(pl.DataFrame({"symbol": [f"S{i}USDT" for i in range(len(SLOTS) + 1)]}))
