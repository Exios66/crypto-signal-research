"""test_no_leakage: features never read the future.

1. Shuffling (or destroying) future labels leaves every feature unchanged.
2. Truncating the input at time t leaves every feature row <= t unchanged, i.e.
   no feature on row t reads a bar or trade stamped later than t.
"""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from csr.bars import one_second_bars
from csr.features.basis import basis_features
from csr.features.flow import flow_imbalance
from csr.features.reversal import large_trade_reversal
from csr.labels import forward_returns
from tests.conftest import make_trades

FLOW_W = [1, 5, 30, 60]


def build(spot_tr, fut_tr):
    sb, fb = one_second_bars(spot_tr), one_second_bars(fut_tr)
    out = flow_imbalance(sb, FLOW_W)
    out = out.join(basis_features(sb, fb, 600, 60), on="ts")
    out = out.join(large_trade_reversal(spot_tr, sb["ts"]), on="ts")
    return out


@pytest.fixture(scope="module")
def data():
    return make_trades(3, 15_000, seed=1), make_trades(3, 15_000, seed=2, price0=50_050.0)


def test_shuffled_labels_leave_features_unchanged(data):
    spot, fut = data
    horizons = [1, 5, 30, 60, 300]
    sl = forward_returns(one_second_bars(spot), horizons)
    fl = forward_returns(one_second_bars(fut), horizons)
    rng = np.random.default_rng(0)

    def shuffle(df):
        return df.with_columns(
            [pl.Series(f"ret_{h}s", rng.permutation(df[f"ret_{h}s"].to_numpy())) for h in horizons])

    def feats(s, f):
        return flow_imbalance(s, FLOW_W).join(basis_features(s, f, 600, 60), on="ts")

    a = feats(sl, fl)
    b = feats(shuffle(sl), shuffle(fl))
    assert a.equals(b)
    assert not any(c.startswith("ret_") for c in a.columns)


@pytest.mark.parametrize("cut_hours", [26, 40, 60])
def test_truncating_future_does_not_change_past_features(data, cut_hours):
    spot, fut = data
    t0 = dt.datetime.combine(spot["ts"].min().date(), dt.time(), dt.UTC)
    cut = t0 + dt.timedelta(hours=cut_hours)
    full = build(spot, fut)
    # Replace everything at/after `cut` with garbage; past features must not move.
    def scramble(tr):
        late = pl.col("ts") >= cut
        return tr.with_columns(
            pl.when(late).then(pl.col("price") * 3).otherwise(pl.col("price")).alias("price"),
            pl.when(late).then(pl.col("quantity") * 100).otherwise(pl.col("quantity")).alias("quantity"),
            pl.when(late).then(-pl.col("side")).otherwise(pl.col("side")).alias("side"),
        )
    scrambled = build(scramble(spot), scramble(fut))
    past = pl.col("ts") < cut
    a, b = full.filter(past), scrambled.filter(past)
    for c in a.columns:
        np.testing.assert_array_equal(a[c].to_numpy(), b[c].to_numpy(), err_msg=c)
    # and the future really did change, so the test has teeth
    assert not full.filter(~past)["flow_60s"].equals(scrambled.filter(~past)["flow_60s"])


def test_pipeline_feature_build_does_not_read_the_future(tmp_path, monkeypatch):
    """The production path (day-by-day bars, previous-day thresholds, decay carried across
    midnight) must also leave every feature before a cut unchanged when later trades change."""
    from csr.config import Study
    from csr.features.build import build_market
    from qdata.paths import partition_dir

    monkeypatch.setenv("QDATA_ROOT", str(tmp_path))
    raw = Study.load().raw
    study = Study({**raw, "window": {"start": "2026-11-01", "end": "2026-11-03", "dev_days": 3,
                                     "holdout_days": 0}})
    monkeypatch.setattr("csr.config.canonical_holdout_days", lambda: frozenset())
    days = [dt.date(2026, 11, d) for d in (1, 2, 3)]
    trades = make_trades(3, 15_000, seed=3, start=days[0])
    cut = dt.datetime(2026, 11, 3, 9, 30, tzinfo=dt.UTC)

    def write(tr):
        for (d,), part in tr.group_by(pl.col("ts").dt.date(), maintain_order=True):
            out = partition_dir("aggTrades", "spot", "BTCUSDT", d)
            out.mkdir(parents=True, exist_ok=True)
            part.write_parquet(out / "part-0.parquet")

    write(trades)
    full = build_market(study, "spot", "BTCUSDT", days, None)
    late = pl.col("ts") >= cut
    write(trades.with_columns(
        pl.when(late).then(pl.col("quantity") * 1000).otherwise(pl.col("quantity")).alias("quantity"),
        pl.when(late).then(-pl.col("side")).otherwise(pl.col("side")).alias("side"),
        pl.when(late).then(pl.col("price") * 2).otherwise(pl.col("price")).alias("price"),
    ))
    scrambled = build_market(study, "spot", "BTCUSDT", days, None)
    feats = [c for c in full.columns if not c.startswith("ret_")]
    a = full.filter(pl.col("ts") < cut).select(feats)
    b = scrambled.filter(pl.col("ts") < cut).select(feats)
    for c in feats:
        np.testing.assert_array_equal(a[c].to_numpy(), b[c].to_numpy(), err_msg=c)
    assert not full.filter(~(pl.col("ts") < cut))["large_rev"].equals(
        scrambled.filter(~(pl.col("ts") < cut))["large_rev"])
