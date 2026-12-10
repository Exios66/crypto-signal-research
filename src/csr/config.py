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
PREREG_TAG = "prereg-v1"
HOLDOUT_ENV = "CSR_OPEN_HOLDOUT"

log = logging.getLogger("csr.config")


class HoldoutLocked(RuntimeError):
    """Raised when code asks for holdout days before the plan is frozen and unlocked."""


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
            assert_holdout_unlocked(self.raw["window"])
        return days

    @property
    def holdout_days(self) -> list[dt.date]:
        """Holdout days. Locked until prereg-v1 exists and CSR_OPEN_HOLDOUT=1 is set."""
        assert_holdout_unlocked(self.raw["window"])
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


# The study calendar, fixed in code so that editing a config cannot move or empty the
# holdout. configs/study.toml must agree with it (tests/test_config.py checks this).
CANONICAL_WINDOW = {"start": "2026-10-07", "end": "2026-12-05", "dev_days": 40,
                    "holdout_days": 20}


@functools.cache
def canonical_holdout_days() -> frozenset[dt.date]:
    """The 20 holdout days (2026-11-16 to 2026-12-05), whatever config is loaded."""
    return frozenset(_split(CANONICAL_WINDOW)[1])


def is_holdout_day(d: dt.date) -> bool:
    return d in canonical_holdout_days()


def tagged_config(repo: Path = REPO_ROOT) -> dict[str, Any] | None:
    """configs/study.toml as frozen at the prereg tag, or None if unavailable."""
    try:
        out = subprocess.run(["git", "show", f"{PREREG_TAG}:configs/study.toml"], cwd=repo,
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return tomllib.loads(out.stdout)


def prereg_tag_exists(repo: Path = REPO_ROOT) -> bool:
    try:
        out = subprocess.run(["git", "tag", "--list", PREREG_TAG], cwd=repo,
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return out.stdout.strip() == PREREG_TAG


def assert_holdout_unlocked(window: dict | None = None) -> None:
    """Raise HoldoutLocked unless the holdout may be read.

    Requires CSR_OPEN_HOLDOUT=1, the prereg-v1 tag, a readable configs/study.toml at
    that tag, and the same [window] in the tagged config, the canonical calendar,
    the working-tree config and (if given) the config actually loaded.
    """
    if os.environ.get(HOLDOUT_ENV) != "1":
        raise HoldoutLocked(
            f"Holdout days are locked. Set {HOLDOUT_ENV}=1 only for the single, final "
            "holdout run (session 13)."
        )
    if not prereg_tag_exists():
        raise HoldoutLocked(f"git tag {PREREG_TAG} not found: freeze the pre-registration first.")
    frozen = tagged_config()
    if frozen is None or "window" not in frozen:
        raise HoldoutLocked(f"configs/study.toml is not readable at tag {PREREG_TAG}.")
    with open(DEFAULT_CONFIG, "rb") as f:
        current = tomllib.load(f)
    windows = {"prereg-v1": frozen["window"], "canonical": CANONICAL_WINDOW,
               "configs/study.toml": current["window"]}
    if window is not None:
        windows["loaded config"] = window
    if any(w != CANONICAL_WINDOW for w in windows.values()):
        raise HoldoutLocked(f"study windows disagree: {windows}")
    changed = sorted(k for k in set(frozen) | set(current) if frozen.get(k) != current.get(k))
    if changed:
        log.warning("configs/study.toml sections changed since %s: %s; list them under "
                    "Deviations in PREREGISTRATION.md", PREREG_TAG, changed)
