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
    assert len(Study.load().holdout_days) == 20


def test_unmeasured_costs_refused():
    with pytest.raises(ValueError):
        Study.load().half_spread("spot", "BTCUSDT")
