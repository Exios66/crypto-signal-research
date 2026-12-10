"""One entry point for every step: ``python -m csr.pipeline <step> [--segment dev|holdout]``.

    data        download + verify, convert to Parquet, data-quality report
    features    1-second bars, labels and features -> <data root>/derived/features/
    costs       half-spread estimates on development days -> results/half_spread.csv
    eval        walk-forward predictions and IC tables -> results/<segment>_ic.csv
    search      cost-aware strategy search + deflated Sharpe -> results/dev_search.csv
    robustness  volatility terciles, groups, bid-ask bounce -> results/robustness_*.csv
    report      figures -> site/figures/

Everything defaults to development days. ``--segment holdout`` is refused until
the pre-registration is tagged and CSR_OPEN_HOLDOUT=1 is set; with it, ``data``
fetches the holdout days, ``eval`` trains on every earlier day and tests on the
holdout, and ``search`` trades only the frozen best development variant.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

from csr import bars as bars_mod
from csr import evaluate, robustness, search
from csr.config import REPO_ROOT, Study, assert_holdout_unlocked
from csr.costs import bounce_half_spread, roll_half_spread
from csr.data import feature_path, load_trades
from csr.features import basis_features, flow_imbalance
from csr.features.reversal import day_quantile, decay, signed_large_counts
from csr.labels import forward_returns, label_col
from qdata import catalog, download, to_parquet

log = logging.getLogger("csr.pipeline")
RESULTS = REPO_ROOT / "results"


def segment_days(study: Study, segment: str) -> list[dt.date]:
    if segment == "dev":
        return study.dev_days
    assert_holdout_unlocked(study.raw["window"])
    return study.holdout_days


# --------------------------------------------------------------------------- data
def cmd_data(study: Study, args: argparse.Namespace) -> None:
    days = segment_days(study, args.segment)
    start, end = days[0].isoformat(), days[-1].isoformat()
    problems = []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            for ds, interval in (("aggTrades", None), ("klines", study["data"]["kline_interval"])):
                res = download.download(mkt, ds, sym, start, end, "daily", interval)
                problems += [r for r in res if r.status in ("failed", "missing")]
    for r in problems:
        log.warning("%s %s: %s", r.status, r.spec.filename, r.detail)
    to_parquet.convert(dates=days)  # holdout zips already on disk stay unconverted
    if args.segment == "dev":
        catalog.write_report(catalog.connect(), REPO_ROOT / "reports" / "data_quality.md",
                             dates=days)
    if problems:
        raise SystemExit(f"{len(problems)} file(s) failed or missing; see warnings above")


# ----------------------------------------------------------------------- features
def build_market(study: Study, market: str, symbol: str, days: list[dt.date],
                 warmup: dt.date | None) -> pl.DataFrame:
    """Bars, labels, flow and large-trade features for one market, built day by day.

    Each day's bars are seeded with the previous day's last trade (price and time), so
    prices and staleness carry across midnight; the large-trade threshold of each day
    is the quantile of the previous day's trade sizes.
    """
    f = study["features"]
    bar_parts, x_parts = [], []
    prev_thr = prev_ts = prev_px = None
    for d in ([warmup] if warmup else []) + days:
        trades = load_trades(market, symbol, [d], study)
        start = dt.datetime.combine(d, dt.time(), dt.UTC)
        b = bars_mod.one_second_bars(trades, start, start + dt.timedelta(days=1),
                                     last_trade_before=prev_ts, last_price_before=prev_px)
        x_parts.append(signed_large_counts(trades, prev_thr, b["ts"]))
        if trades.height:
            prev_thr = day_quantile(trades, f["large_trade_quantile"])
            prev_ts, prev_px = trades["ts"][-1], float(trades["price"][-1])
        bar_parts.append(b)
        log.info("bars %s %s %s: %d trades", market, symbol, d, trades.height)
    bars = pl.concat(bar_parts)
    out = forward_returns(bars, study.horizons)
    skip = forward_returns(bars, study.horizons, skip=1)
    out = out.with_columns(skip.select([label_col(h, 1) for h in study.horizons]))
    out = out.with_columns(flow_imbalance(bars, f["flow_windows_s"]).drop("ts"))
    rev = decay(np.concatenate(x_parts), f["large_trade_decay_s"])
    return out.with_columns(pl.Series("large_rev", rev).fill_nan(None))


def cmd_features(study: Study, args: argparse.Namespace) -> None:
    days = segment_days(study, args.segment)
    i0 = study.days.index(days[0])
    warmup = study.days[i0 - 1] if i0 > 0 else None  # previous day: thresholds + rolling state
    f = study["features"]
    for sym in study["data"]["symbols"]:
        per_market = {m: build_market(study, m, sym, days, warmup) for m in study["data"]["markets"]}
        basis = basis_features(per_market["spot"], per_market["futures"],
                               f["basis_zscore_window_s"], f["basis_min_periods_s"])
        for mkt, df in per_market.items():
            df = (
                df.join(basis, on="ts", how="left")
                .with_columns(pl.col("ts").dt.date().alias("date"))
                .filter(pl.col("date").is_in(days))
            )
            out = feature_path(args.segment, sym, mkt)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(out, compression="zstd")
            log.info("wrote %s (%d rows)", out, df.height)


# -------------------------------------------------------------------------- costs
def cmd_costs(study: Study, args: argparse.Namespace) -> None:
    rows = []
    for sym in study["data"]["symbols"]:
        for mkt in study["data"]["markets"]:
            for d in study.dev_days:
                t = load_trades(mkt, sym, [d], study)
                b = bounce_half_spread(t)
                rows.append({"symbol": sym, "market": mkt, "date": d,
                             "bounce_half_spread_bps": b["half_spread"] * 1e4,
                             "n_pairs": b["n_pairs"],
                             "roll_half_spread_bps": roll_half_spread(t["price"].to_numpy()) * 1e4})
    daily = pl.DataFrame(rows)
    summary = daily.group_by("symbol", "market").agg(
        pl.col("bounce_half_spread_bps").median().alias("half_spread_bps_median"),
        pl.col("bounce_half_spread_bps").quantile(0.9).alias("half_spread_bps_p90"),
        pl.col("roll_half_spread_bps").median().alias("roll_bps_median"),
        pl.col("n_pairs").sum(),
    ).sort("symbol", "market")
    args.results.mkdir(parents=True, exist_ok=True)
    daily.write_csv(args.results / "half_spread_daily.csv")
    summary.write_csv(args.results / "half_spread.csv")
    log.info("half spreads (bps):\n%s", summary)
    for r in summary.iter_rows(named=True):
        log.info("configs/study.toml  %s_%s = %.4f", r["market"], r["symbol"],
                 r["half_spread_bps_median"])


# --------------------------------------------------------------------- eval etc.
def cmd_eval(study: Study, args: argparse.Namespace) -> None:
    evaluate.run(study, args.segment, args.results, getattr(args, "reuse_preds", False))


def cmd_search(study: Study, args: argparse.Namespace) -> None:
    if args.segment == "dev":
        search.run(study, "dev", args.results)
    else:
        log.info("holdout strategy: %s", search.run_frozen(study, args.results))


def cmd_robustness(study: Study, args: argparse.Namespace) -> None:
    robustness.run(study, args.results)


def cmd_report(study: Study, args: argparse.Namespace) -> None:
    from csr import figures

    out = getattr(args, "figures", None) or REPO_ROOT / "site" / "figures"
    res = args.results
    if (res / "dev_ic.csv").exists():
        figures.ic_by_horizon(pl.read_csv(res / "dev_ic.csv"), out / "ic_by_horizon.png")
    seg = "holdout" if (res / "holdout_daily_ic.csv").exists() else "dev"
    if (res / f"{seg}_daily_ic.csv").exists():
        figures.daily_ic_panels(pl.read_csv(res / f"{seg}_daily_ic.csv", try_parse_dates=True),
                                pl.read_csv(res / f"{seg}_ic.csv"), study,
                                out / f"{seg}_ic_by_day.png",
                                horizon=60 if 60 in study.horizons else study.horizons[-1])
    if (res / "dev_dsr.json").exists():
        dsr = json.loads((res / "dev_dsr.json").read_text())
        daily = pl.read_csv(res / "dev_search_daily.csv", try_parse_dates=True).filter(
            pl.col("variant") == dsr["best_variant"])
        figures.gross_vs_net(daily["date"].to_list(), daily["gross"].to_numpy(),
                             daily["net"].to_numpy(), out / "gross_vs_net.png",
                             title=dsr["best_variant"])
        figures.sharpe_deflation(dsr["sr"], dsr["sr0"], dsr["dsr"], dsr["n_variants"],
                                 out / "sharpe_deflation.png")
    from csr import summary

    written = [summary.write(res, "dev")] + ([summary.write(res, seg)] if seg != "dev" else [])
    log.info("figures in %s; summaries %s", out, [str(w) for w in written])


STEPS = {"data": cmd_data, "features": cmd_features, "costs": cmd_costs, "eval": cmd_eval,
         "search": cmd_search, "robustness": cmd_robustness, "report": cmd_report}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=list(STEPS))
    p.add_argument("--config", type=Path, help="study TOML (default configs/study.toml)")
    p.add_argument("--segment", choices=["dev", "holdout"], default="dev")
    p.add_argument("--results", type=Path, default=RESULTS, help="results folder (default results/)")
    p.add_argument("--figures", type=Path, help="figures folder (default site/figures/)")
    p.add_argument("--reuse-preds", action="store_true",
                   help="eval: resume from saved predictions newer than their features")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    study = Study.load(args.config)
    STEPS[args.step](study, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
