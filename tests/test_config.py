import datetime as dt

import pytest

from csr import config
from csr.config import HoldoutLocked, Study


def test_window_is_60_days_split_40_20():
    s = Study.load()
    assert len(s.days) == 60
    assert len(s.dev_days) == 40
    assert s.days[0] == dt.date.fromisoformat(s["window"]["start"])
    assert s.days[-1] == dt.date.fromisoformat(s["window"]["end"])


def test_holdout_locked_without_env(monkeypatch):
    monkeypatch.delenv(config.HOLDOUT_ENV, raising=False)
    with pytest.raises(HoldoutLocked):
        _ = Study.load().holdout_days


def test_holdout_locked_without_tag(monkeypatch):
    monkeypatch.setenv(config.HOLDOUT_ENV, "1")
    monkeypatch.setattr(config, "prereg_tag_exists", lambda repo=None: False)
    with pytest.raises(HoldoutLocked):
        _ = Study.load().holdout_days


def test_holdout_opens_with_tag_and_env(monkeypatch):
    monkeypatch.setenv(config.HOLDOUT_ENV, "1")
    monkeypatch.setattr(config, "prereg_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", lambda repo=None: Study.load().raw)
    assert len(Study.load().holdout_days) == 20


def test_config_matches_canonical_calendar():
    assert Study.load()["window"] == config.CANONICAL_WINDOW
    assert min(config.canonical_holdout_days()) == dt.date(2026, 11, 16)
    assert max(config.canonical_holdout_days()) == dt.date(2026, 12, 5)


def test_holdout_refused_if_tagged_config_unreadable(monkeypatch):
    monkeypatch.setenv(config.HOLDOUT_ENV, "1")
    monkeypatch.setattr(config, "prereg_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", lambda repo=None: None)
    with pytest.raises(HoldoutLocked):
        config.assert_holdout_unlocked()


def test_holdout_refused_for_a_different_loaded_window(monkeypatch):
    monkeypatch.setenv(config.HOLDOUT_ENV, "1")
    monkeypatch.setattr(config, "prereg_tag_exists", lambda repo=None: True)
    monkeypatch.setattr(config, "tagged_config", lambda repo=None: Study.load().raw)
    raw = Study.load().raw
    other = Study({**raw, "window": {**raw["window"], "dev_days": 30, "holdout_days": 30}})
    with pytest.raises(HoldoutLocked):
        _ = other.holdout_days


def test_unmeasured_costs_refused():
    raw = Study.load().raw
    s = Study({**raw, "costs": {**raw["costs"], "half_spread_bps": {"spot_BTCUSDT": float("nan")}}})
    with pytest.raises(ValueError):
        s.half_spread("spot", "BTCUSDT")
    assert Study.load().half_spread("spot", "BTCUSDT") > 0


def test_custom_config_cannot_relabel_holdout_as_dev(monkeypatch):
    monkeypatch.delenv(config.HOLDOUT_ENV, raising=False)
    raw = Study.load().raw
    sneaky = Study({**raw, "window": {**raw["window"], "dev_days": 60, "holdout_days": 0}})
    with pytest.raises(HoldoutLocked):
        _ = sneaky.dev_days


def test_loader_guard_uses_canonical_holdout(monkeypatch):
    from csr.data import _guard

    monkeypatch.delenv(config.HOLDOUT_ENV, raising=False)
    raw = Study.load().raw
    sneaky = Study({**raw, "window": {**raw["window"], "dev_days": 60, "holdout_days": 0}})
    with pytest.raises(HoldoutLocked):
        _guard([dt.date(2026, 12, 5)], sneaky)
    _guard([dt.date(2026, 11, 1)], sneaky)  # a development day is fine


def test_holdout_refused_if_window_changed_since_tag(monkeypatch):
    monkeypatch.setenv(config.HOLDOUT_ENV, "1")
    monkeypatch.setattr(config, "prereg_tag_exists", lambda repo=None: True)
    raw = Study.load().raw
    frozen = {**raw, "window": {**raw["window"], "start": "2026-10-01"}}
    monkeypatch.setattr(config, "tagged_config", lambda repo=None: frozen)
    with pytest.raises(HoldoutLocked):
        config.assert_holdout_unlocked()
