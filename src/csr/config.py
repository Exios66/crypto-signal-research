"""Study configuration (configs/study.toml) and the development / holdout calendar."""

from __future__ import annotations

import datetime as dt
import functools
import logging
import math
import os
import subprocess
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "study.toml"
PHASE2_CONFIG = REPO_ROOT / "configs" / "phase2.toml"
PREREG_TAG = "prereg-v1"
PREREG2_TAG = "prereg-v2"
HOLDOUT_ENV = "CSR_OPEN_HOLDOUT"
FORWARD_ENV = "CSR_OPEN_FORWARD"

log = logging.getLogger("csr.config")


class HoldoutLocked(RuntimeError):
    """Raised when code asks for holdout days before the plan is frozen and unlocked."""


class Phase2Locked(RuntimeError):
    """Raised when phase 2 would touch real data before prereg-v2, or forward days unlocked."""


@dataclass(frozen=True)
class Study:
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: Path | str | None = None) -> Study:
        with open(path or DEFAULT_CONFIG, "rb") as f:
            return cls(tomllib.load(f))

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @cached_property
    def days(self) -> list[dt.date]:
        w = self.raw["window"]
        start, end = dt.date.fromisoformat(w["start"]), dt.date.fromisoformat(w["end"])
        days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
        if len(days) != w["dev_days"] + w["holdout_days"]:
            raise ValueError(
                f"window has {len(days)} days but dev_days + holdout_days = "
                f"{w['dev_days'] + w['holdout_days']}"
            )
        return days

    @property
    def dev_days(self) -> list[dt.date]:
        """Development days. A config whose "development" days reach into the canonical
        holdout (configs/study.toml) is treated as asking for holdout data."""
        days = self.days[: self.raw["window"]["dev_days"]]
        if set(days) & canonical_holdout_days():
            assert_holdout_unlocked()
        return days

    @property
    def holdout_days(self) -> list[dt.date]:
        """Holdout days. Locked until prereg-v1 exists and CSR_OPEN_HOLDOUT=1 is set."""
        assert_holdout_unlocked()
        return self.days[self.raw["window"]["dev_days"]:]

    @property
    def horizons(self) -> list[int]:
        return list(self.raw["labels"]["horizons_s"])

    def half_spread(self, market: str, symbol: str) -> float:
        """Half spread as a fraction of price. Raises if not yet measured."""
        bps = self.raw["costs"]["half_spread_bps"][f"{market}_{symbol}"]
        if math.isnan(bps):
            raise ValueError(f"half spread for {market} {symbol} not set in configs/study.toml")
        return bps / 1e4

    def taker_fee(self, market: str) -> float:
        return self.raw["costs"][f"{market}_taker_fee"]


def _split(window: dict) -> tuple[list[dt.date], list[dt.date]]:
    start, end = dt.date.fromisoformat(window["start"]), dt.date.fromisoformat(window["end"])
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    return days[: window["dev_days"]], days[window["dev_days"]:]


@functools.cache
def canonical_holdout_days() -> frozenset[dt.date]:
    """Holdout days of the repository's own configs/study.toml, whatever config is loaded."""
    with open(DEFAULT_CONFIG, "rb") as f:
        return frozenset(_split(tomllib.load(f)["window"])[1])


def is_holdout_day(d: dt.date) -> bool:
    return d in canonical_holdout_days()


def tagged_config(repo: Path = REPO_ROOT, tag: str = PREREG_TAG,
                  path: str = "configs/study.toml") -> dict[str, Any] | None:
    """A config file as frozen at a tag (default: study.toml at prereg-v1), or None."""
    try:
        out = subprocess.run(["git", "show", f"{tag}:{path}"], cwd=repo,
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return tomllib.loads(out.stdout)


def tag_exists(tag: str, repo: Path = REPO_ROOT) -> bool:
    try:
        out = subprocess.run(["git", "tag", "--list", tag], cwd=repo,
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return out.stdout.strip() == tag


def prereg_tag_exists(repo: Path = REPO_ROOT) -> bool:
    return tag_exists(PREREG_TAG, repo)


def prereg2_tag_exists(repo: Path = REPO_ROOT) -> bool:
    return tag_exists(PREREG2_TAG, repo)


def load_phase2(path: Path | None = None) -> dict[str, Any]:
    with open(path or PHASE2_CONFIG, "rb") as f:
        return tomllib.load(f)


def forward_days(p2: dict[str, Any]) -> list[dt.date]:
    start = dt.date.fromisoformat(p2["forward"]["start"])
    return [start + dt.timedelta(days=i) for i in range(p2["forward"]["days"])]


# First forward day as declared in PREREGISTRATION_PHASE2.md. The lock starts at the earlier
# of this and the config's [forward].start, so editing the config can never unlock a day.
FORWARD_LOCK_FROM = dt.date(2026, 12, 6)


@functools.cache
def canonical_forward_start() -> dt.date:
    """First locked forward day: configs/phase2.toml's start, never later than declared."""
    return min(FORWARD_LOCK_FROM, dt.date.fromisoformat(load_phase2()["forward"]["start"]))


def is_forward_day(d: dt.date) -> bool:
    """Forward days, and anything later, are locked like the holdout."""
    return d >= canonical_forward_start()


def assert_phase2_frozen(study: Study | None = None) -> None:
    """Phase 2 runs on real data only after configs/phase2.toml is frozen at prereg-v2.

    The pre-registration is declared before the simulator sees any data; this keeps it so.
    With ``study`` (every phase-2 step passes the Study it runs on, whichever file it was
    loaded from), its signal sections must also equal the prereg-v1 study config, which must
    be readable. Without it (the data loaders' guard) only the phase-2 config is checked.
    """
    if not prereg2_tag_exists():
        raise Phase2Locked(f"git tag {PREREG2_TAG} not found: freeze PREREGISTRATION_PHASE2.md "
                           "and configs/phase2.toml before running phase 2 on real data.")
    frozen = tagged_config(tag=PREREG2_TAG, path="configs/phase2.toml")
    if frozen is None:
        raise Phase2Locked(f"configs/phase2.toml cannot be read at tag {PREREG2_TAG}: the tag must "
                           "point at the commit that freezes PREREGISTRATION_PHASE2.md and the config.")
    current = load_phase2()
    if frozen["forward"] != current["forward"]:
        raise Phase2Locked(f"configs/phase2.toml [forward] differs from the {PREREG2_TAG} version.")
    changed = sorted(k for k in set(frozen) | set(current) if frozen.get(k) != current.get(k))
    if changed:
        log.warning("configs/phase2.toml sections changed since %s: %s; list them under "
                    "Deviations in PREREGISTRATION_PHASE2.md", PREREG2_TAG, changed)
    if study is not None:
        if tagged_config() is None:
            raise Phase2Locked(f"configs/study.toml cannot be read at tag {PREREG_TAG}: phase 2 "
                               "trades phase 1's registered predictions and needs that tag.")
        _check_study_config(Phase2Locked, SIGNAL_SECTIONS, current=study.raw)


def assert_forward_unlocked() -> None:
    if os.environ.get(FORWARD_ENV) != "1":
        raise Phase2Locked(f"Forward days are locked. Set {FORWARD_ENV}=1 only for the single "
                           "confirmatory run (`make phase2-forward`).")
    assert_phase2_frozen()


def assert_holdout_unlocked() -> None:
    if os.environ.get(HOLDOUT_ENV) != "1":
        raise HoldoutLocked(
            f"Holdout days are locked. Set {HOLDOUT_ENV}=1 only for the single, final "
            "holdout run (`make holdout`)."
        )
    if not prereg_tag_exists():
        raise HoldoutLocked(f"git tag {PREREG_TAG} not found: freeze the pre-registration first.")
    _check_study_config(HoldoutLocked)


# The study.toml sections that make phase 1's predictions. Phase 2 trades those predictions
# as registered ("unchanged", configs/phase2.toml), so it refuses if any of them moved.
SIGNAL_SECTIONS = ("window", "data", "labels", "features", "cv", "models")


def working_study_config() -> dict[str, Any]:
    """configs/study.toml as it is in the working tree."""
    with open(DEFAULT_CONFIG, "rb") as f:
        return tomllib.load(f)


def _check_study_config(error: type[Exception], fixed: tuple[str, ...] = ("window",),
                        current: dict[str, Any] | None = None) -> None:
    """A study config (``current``; default configs/study.toml) against prereg-v1: the
    ``fixed`` sections must match; other changes are logged as deviations."""
    frozen = tagged_config()
    if frozen is not None:
        if current is None:
            current = working_study_config()
        for section in fixed:
            if frozen.get(section) != current.get(section):
                raise error(f"study config [{section}] differs from the prereg-v1 configs/study.toml.")
        changed = sorted(k for k in set(frozen) | set(current) if frozen.get(k) != current.get(k))
        if changed:
            log.warning("study config sections changed since %s: %s; list them under "
                        "Deviations in PREREGISTRATION.md", PREREG_TAG, changed)
