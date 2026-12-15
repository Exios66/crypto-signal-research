"""One entry point for every step: ``python -m csr.pipeline <step>`` (or the ``csr`` script).

    data      download aggTrades + 1m klines, verify checksums, convert to Parquet,
              write results/data_quality.md and daily_activity.csv
    spreads   half-spread estimates on development days -> results/half_spreads.csv
    features  1-second bars, labels and features -> <data root>/derived/features/
    eval      walk-forward predictions, IC tables, volatility-tercile cut, lead-lag -> results/
    search    pre-registered strategy grid, costs, deflated Sharpe, break-even costs -> results/
    report    figures and results/summary.md
    holdout   the single pre-registered holdout run (features, eval, best strategy, report)

Phase 2 (PREREGISTRATION_PHASE2.md; refused until tag prereg-v2 exists):

    phase2            quote proxies + the 144-variant grid on development days, selection
    phase2-holdout    every variant on the holdout; the selected one against the baseline
    phase2-forward    the confirmatory forward window (also needs CSR_OPEN_FORWARD=1)

Every step touches development days only, except ``holdout`` (and ``data --segment
holdout``), which are refused until the pre-registration is tagged and
CSR_OPEN_HOLDOUT=1 is set.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

from csr import analysis, costs, evaluate, phase2, robustness, strategy
from csr.config import (
    REPO_ROOT,
    Study,
    assert_forward_unlocked,
    assert_holdout_unlocked,
    assert_phase2_frozen,
    forward_days,
    load_phase2,
)
from csr.features.build import build_features
from qdata import catalog, download, to_parquet

log = logging.getLogger("csr.pipeline")
RESULTS = REPO_ROOT / "results"


class DataIncomplete(RuntimeError):
    """A file the study needs could not be downloaded and verified."""


def segment_days(study: Study, segment: str) -> list[dt.date]:
    if segment == "dev":
        return study.dev_days
    assert_holdout_unlocked()
    if segment == "forward":
        assert_forward_unlocked()
        return forward_days(load_phase2())
    return study.holdout_days


def cmd_data(study: Study, args: argparse.Namespace) -> None:
    days = segment_days(study, args.segment)
    start, end = days[0].isoformat(), days[-1].isoformat()
    problems = []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            for ds, interval in (("aggTrades", None), ("klines", study["data"]["kline_interval"])):
                for r in download.download(mkt, ds, sym, start, end, "daily", interval):
                    if r.status in ("failed", "missing"):
                        problems.append(f"{r.status}: {r.spec.filename} {r.detail}")
    if problems:
        raise DataIncomplete("\n".join(problems))
    to_parquet.convert()
    if args.segment == "forward":  # reported apart: the phase-1 data report stays as published
        out = args.results / "phase2"
        out.mkdir(parents=True, exist_ok=True)
        catalog.write_report(catalog.connect(), out / "forward_data_quality.md", set(days))
        analysis.daily_activity(days).write_csv(out / "forward_daily_activity.csv",
                                                float_precision=2)
        return
    reported = study.dev_days if args.segment == "dev" else study.days
    catalog.write_report(catalog.connect(), args.results / "data_quality.md", set(reported))
    analysis.daily_activity(reported).write_csv(args.results / "daily_activity.csv",
                                                float_precision=2)


def cmd_spreads(study: Study, args: argparse.Namespace) -> None:
    for r in costs.measure(study, study.dev_days, args.results).iter_rows(named=True):
        log.info("%-7s %s half spread %.4f bps (Roll %.4f bps, tick %.4f bps)", r["market"],
                 r["symbol"], r["half_spread_bps"], r["roll_bps"], r["tick_bps"])


def cmd_features(study: Study, args: argparse.Namespace) -> None:
    build_features(study, "dev", study.dev_days)


def cmd_eval(study: Study, args: argparse.Namespace) -> None:
    evaluate.run(study, "dev", args.results)
    robustness.run(study, "dev", args.results)
    analysis.write_lead_lag(study, "dev", args.results)


def cmd_search(study: Study, args: argparse.Namespace) -> None:
    strategy.search(study, args.results)
    analysis.write_break_even("dev", args.results)


def cmd_report(study: Study, args: argparse.Namespace) -> None:
    from csr import report

    report.build(study, args.results)


def cmd_holdout(study: Study, args: argparse.Namespace) -> None:
    from csr import report

    assert_holdout_unlocked()
    build_features(study, "holdout", study.holdout_days)
    evaluate.run(study, "holdout", args.results)
    analysis.write_lead_lag(study, "holdout", args.results)
    strategy.holdout(study, args.results)
    analysis.write_break_even("holdout", args.results)
    report.build(study, args.results)


def cmd_phase2(study: Study, args: argparse.Namespace) -> None:
    assert_phase2_frozen(study)
    phase2.assert_open(args.results, "search")
    p2 = load_phase2()
    phase2.build_inputs(study, p2, "dev", study.dev_days)
    phase2.search(study, p2, args.results)
    phase2.write_summary(args.results)


def cmd_phase2_holdout(study: Study, args: argparse.Namespace) -> None:
    assert_phase2_frozen(study)
    assert_holdout_unlocked()
    phase2.assert_open(args.results, "holdout")
    p2 = load_phase2()
    phase2.freeze_selection(p2, args.results, "holdout")
    phase2.build_inputs(study, p2, "holdout", study.holdout_days)
    phase2.holdout(study, p2, args.results)
    phase2.write_summary(args.results)


def cmd_phase2_forward(study: Study, args: argparse.Namespace) -> None:
    assert_forward_unlocked()
    assert_phase2_frozen(study)
    assert_holdout_unlocked()
    phase2.assert_open(args.results, "forward")
    p2 = load_phase2()
    phase2.freeze_selection(p2, args.results, "forward")   # before forward IC or data exist
    days = forward_days(p2)
    cmd_data(study, argparse.Namespace(segment="forward", results=args.results))
    build_features(study, "forward", days)
    evaluate.run(study, "forward", args.results / "phase2")
    phase2.build_inputs(study, p2, "forward", days)
    phase2.forward(study, p2, args.results)
    phase2.write_summary(args.results)


STEPS = {"data": cmd_data, "spreads": cmd_spreads, "features": cmd_features, "eval": cmd_eval,
         "search": cmd_search, "report": cmd_report, "holdout": cmd_holdout,
         "phase2": cmd_phase2, "phase2-holdout": cmd_phase2_holdout,
         "phase2-forward": cmd_phase2_forward}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=list(STEPS))
    p.add_argument("--config", type=Path, help="study TOML (default configs/study.toml)")
    p.add_argument("--segment", choices=["dev", "holdout", "forward"], default="dev",
                   help="days for the data step (default dev)")
    p.add_argument("--results", type=Path, default=RESULTS, help="results folder (default results/)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        datefmt="%H:%M:%S")
    STEPS[args.step](Study.load(args.config), args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
