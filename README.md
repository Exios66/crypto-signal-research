# crypto-signal-research

**Question.** Do order-flow imbalance, the futures-spot basis, or reversal after
large trades predict BTC and ETH returns over 1 second to 5 minutes, out of
sample and after trading costs?

**Result.** The test (holdout days 41-60) has not been run yet. The plan is
pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) and will be frozen at
git tag `prereg-v1` before any holdout day is read; the holdout result will be
reported whatever it shows.

On the development days (1-40, where settings were chosen; full tables in
[`results/SUMMARY.md`](results/SUMMARY.md)):

* **Order flow** predicts the next seconds in the expected direction in all four
  markets, strongest at 5 s (mean daily IC 0.09-0.13 for the 5-second window) and
  fading by 5 minutes. The 1-second window points the wrong way at a 1-second
  horizon; the label that skips one bar turns it positive, so that is bid-ask bounce.
* **Basis:** spot moves toward futures (one-variable IC up to 0.21 on spot at
  1-5 s), but futures do not revert toward spot: the pre-registered sign for the
  futures market is wrong (IC -0.04 to 0).
* **Large-trade reversal:** IC about 0.01, at most.
* **After costs nothing survives.** 36 of the 40 strategy variants make money
  before costs and none after the taker fee and half spread; the best has a daily
  net Sharpe of -0.26 and a deflated Sharpe of 0.

## Rerun everything

```bash
uv sync                    # Python 3.12 + pinned dependencies (uv.lock)
make all                   # data -> features -> eval -> report
make test                  # the test suite
```

`make all` downloads ~60 days of Binance Vision `aggTrades` and 1-minute klines
for BTCUSDT and ETHUSDT (spot and USD-M futures), verifies every file against its
published SHA-256 checksum, converts to Parquet and rebuilds every number.
Data goes to `$QDATA_ROOT` (default `~/quant-data/`), **outside** this repo.

| Step | Command | Output |
|------|---------|--------|
| Download + verify + Parquet + quality report | `make data` | `$QDATA_ROOT/raw`, `$QDATA_ROOT/parquet`, `reports/data_quality.md` |
| Bars, labels, features (development days) | `make features` | `$QDATA_ROOT/derived/features/` |
| Half spreads (input to the cost model) | `make costs` | `results/half_spread.csv` |
| Walk-forward predictions + IC tables | `make eval` | `results/dev_ic.csv`, `dev_daily_ic.csv` |
| Strategy search + deflated Sharpe | `make search` | `results/dev_search.csv`, `dev_dsr.json`, `runs.csv` |
| Robustness cuts | `make robustness` | `results/robustness_*.csv` |
| Figures + summary | `make report` | `site/figures/`, `results/SUMMARY.md` |
| Holdout, once, after `prereg-v1` | `make holdout` | `results/holdout_*`, `HOLDOUT_SUMMARY.md` |

On the 40 development days `make all` takes about 45 minutes on a 4-core machine
after the ~2 GB download: features 0.5 min, evaluation ~30 min (10,000-draw block
bootstraps for 250 IC series), search 1 min, robustness 9 min.
`make eval EVAL_ARGS=--reuse-preds` resumes an interrupted evaluation from the
predictions it has already saved.

### Performance note: the C module

`make bench` times the flow-imbalance loop on 40 days of 1-second bars
(3.46 million bars, 4-core x86_64 Linux, best of 3):

| window | polars | NumPy | C | C vs NumPy | identical to NumPy |
|---:|---:|---:|---:|---:|:---:|
| 1 s | 0.081 s | 0.073 s | 0.014 s | 5.1x | yes |
| 5 s | 0.079 s | 0.113 s | 0.014 s | 7.9x | yes |
| 30 s | 0.066 s | 0.236 s | 0.035 s | 6.8x | yes |
| 60 s | 0.075 s | 0.461 s | 0.081 s | 5.7x | yes |

The C loop is 5-8x faster than the NumPy reference and matches it bit for bit,
but the pipeline already uses polars, which is about as fast, and the whole
feature build takes half a minute of a ~45-minute run. The time goes to the
bootstrap, so the C module stays optional and is not wired into the pipeline.

The pieces run on their own too:

```bash
uv run python -m qdata.download spot aggTrades BTCUSDT 2026-11-01 2026-11-03
uv run python -m qdata.download futures klines ETHUSDT 2026-11-01 2026-11-03 --interval 1m
uv run python -m qdata.to_parquet
uv run python -m qdata.catalog --report reports/data_quality.md
```

## Layout

```
PREREGISTRATION.md   frozen plan (tag prereg-v1)
configs/study.toml   window, horizons, feature settings, CV, costs, variant budget
Makefile             make data / features / eval / report / holdout
src/qdata/           shared data layer (also used by vol-forecast-hedge-lab)
  paths.py             data root, Binance Vision URLs, partition layout
  download.py          fetch zips, verify .CHECKSUM, skip files present
  to_parquet.py        header detection, us/ms -> UTC ns, side, dedup, zstd Parquet
  catalog.py           DuckDB views + data-quality report
src/csr/
  config.py            study config + holdout lock
  data.py              loaders (holdout-guarded)
  bars.py              1-second bars from aggTrades
  labels.py            forward log returns per horizon
  features/            flow.py, basis.py, reversal.py
  cv.py                purged walk-forward splits with embargo
  models.py            sign rule, one-variable OLS, ridge
  metrics.py           IC, block bootstrap, hit rate, Newey-West
  evaluate.py          walk-forward predictions + IC tables (dev and holdout)
  backtest.py          cost-aware strategy P&L
  search.py            strategy search over the variant grid + DSR of the best
  robustness.py        volatility terciles, groups, bid-ask bounce
  costs.py             half-spread estimators (bounce, Roll)
  dsr.py               deflated Sharpe ratio
  runs.py              variant log + budget
  native/flow.c        optional C version of the flow loop (make native / make bench)
  figures.py           every chart on the site
  summary.py           results/SUMMARY.md
  pipeline.py          the make targets
tests/               leakage, splits, metrics, accounting, DSR, parsing
site/index.qmd       case-study page
docs/DESIGN.md       full design: both projects, methods, engineering decisions
docs/PLAN.md         build plan and session checklist
```

## Guard rails

* **No raw data in git.** The Binance Vision licence does not allow re-hosting the
  files; `.gitignore` blocks zips, checksums and Parquet even if the data root is
  pointed inside the repo.
* **Holdout lock.** Any request for a holdout day raises `HoldoutLocked` unless git
  tag `prereg-v1` exists *and* `CSR_OPEN_HOLDOUT=1` is set.
* **No look-ahead.** Bars are stamped at their start and used at their end;
  `tests/test_no_leakage.py` scrambles the future and checks past features do not move.
* **Honest search.** Every strategy variant is logged in `results/runs.csv`; the
  code stops at the pre-registered budget, and the best Sharpe is deflated.

## Data and licences

Code: MIT (see `LICENSE`).
Contains data from Binance Vision, CC BY-NC-SA 4.0. Charts and tables derived from
that data carry the same licence. This is non-commercial research: no ads, no paid
content, and no trading signals offered to others.
