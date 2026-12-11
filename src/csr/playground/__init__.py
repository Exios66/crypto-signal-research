"""Exploratory studies that sit beside the pre-registered phases and never feed them.

Every playground study reads only days *before* the study window (configs/study.toml
``[window].start``): the development, holdout and forward days stay untouched, so
nothing learned here can leak into phase 1 or phase 2. A finding that looks useful is
a hypothesis for a new, separately pre-registered phase, not evidence.
"""

from __future__ import annotations

import datetime as dt

from csr.config import Study


class PlaygroundDayRefused(RuntimeError):
    """A playground study asked for a day inside or after the study window."""


def assert_pre_window(days: list[dt.date], study: Study | None = None) -> None:
    start = (study or Study.load()).days[0]
    bad = sorted(d for d in days if d >= start)
    if bad:
        raise PlaygroundDayRefused(
            f"playground studies use days before {start} only; refused {len(bad)} day(s) "
            f"from {bad[0]}")
