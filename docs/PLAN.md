# Build plan and session log

Plan of record: "Researcher project build plans" (2026-12-06). ~15 sessions, $0,
on the Mac mini. Project B (`vol-forecast-hedge-lab`) imports `src/qdata/` from here.

## Setup before session 1

- [x] Public repo `crypto-signal-research`, MIT licence
- [ ] Public repo `vol-forecast-hedge-lab`, MIT licence
- [x] Python 3.12 with uv; duckdb, polars, pyarrow, numpy, scipy, statsmodels, arch,
      scikit-learn, matplotlib, pytest, requests (`pyproject.toml`; lightgbm optional: `uv sync --extra ml`)
- [x] Data folder outside the repo (`$QDATA_ROOT`, default `~/quant-data/`); data patterns in `.gitignore`
- [ ] Read the Binance Vision Terms of Use once; record the non-commercial-use decision in README

## Shared data layer (`src/qdata/`)

- [x] `download.py`: fetch zips, verify SHA-256 against `.CHECKSUM`, skip files present
- [x] `to_parquet.py`: read from zip, detect header, normalize types and timestamps
      (us/ms -> UTC ns), add side, de-duplicate ids, zstd Parquet `market=/symbol=/date=`
- [x] `catalog.py`: DuckDB views + data-quality report (rows/day, gaps > 60 s, duplicate ids, jumps > 5%)
- [x] Paths confirmed on data.binance.vision (2026-12-06):
      `spot/daily/aggTrades/<S>/<S>-aggTrades-<D>.zip`,
      `futures/um/daily/aggTrades/<S>/<S>-aggTrades-<D>.zip`,
      `{spot,futures/um}/daily/klines/<S>/1m/<S>-1m-<D>.zip`, monthly analogues.
      Spot files: no header, microseconds, `True/False`. Futures: header row, milliseconds, `true/false`.

## Session checklist (Project A)

- [x] 1: setup, repo, downloader with checksums
- [x] 2: Parquet conversion, timestamp normalization and its test
- [x] 3: data-quality report on the 40 development days; no duplicates or >5% jumps; one
      27-minute USD-M futures outage (2026-10-27) handled with stale-bar masking
- [x] 4: 1-second bars and labels (stale masking, midnight carry, skip-one-bar labels)
- [ ] 5: write and tag the pre-registration  *(draft complete; re-verify fees on the day, then tag)*
- [x] 6: flow features and tests
- [x] 7: basis and large-trade features (pipeline-level leakage test included)
- [x] 8: purged walk-forward splits and leakage tests
- [x] 9: univariate results on development days (`results/dev_ic.csv`, `dev_daily_ic.csv`)
- [x] 10: ridge model, IC and hit-rate tables
- [x] 11: cost-aware backtest and accounting test; strategy search (`results/dev_search.csv`)
- [x] 12: variant log, deflated Sharpe, robustness cuts (`results/robustness_*.csv`)
- [x] 12b: optional C module (`make native`, `make bench`)
- [ ] 13: open the holdout once; record the result  (`make holdout`, after `prereg-v1`)
- [x] 9-12 run on the real 40 development days (2026-12-10): `results/dev_*.csv`,
      `dev_dsr.json`, `runs.csv` (40 of 60 variants), `robustness_*.csv`, `SUMMARY.md`
- [ ] 14: figures and the case study page  *(4 figures from the real development run are in
      `site/figures/`; page text TODO)*
- [ ] 15: README, one-command rerun, PR to the portfolio site

## Tests that must pass

- [x] `test_no_leakage`: shuffled labels leave features unchanged; scrambling the future leaves past features unchanged
      (feature functions, and the pipeline's own day-by-day build in `test_pipeline_smoke.py`)
- [x] `test_cv`: no training label window overlaps a test day; embargo respected
- [x] `test_metrics`: IC and hit rate match hand values; Newey-West matches statsmodels
- [x] `test_backtest`: cash + units x price reconciles every step; zero signal is exactly zero
- [x] `test_dsr`: reproduces a hand-worked example

## Development-day findings (2026-12-10; days 1-40, not the test)

* Flow imbalance: expected sign in all four markets, peak at 5 s, decays by 300 s.
  `flow_1s` at 1 s is negative from bid-ask bounce; the skip-one-bar label turns it positive.
* Basis: spot follows futures (spot IC ~0.2 at 1-5 s); futures do **not** revert to spot,
  so the draft pre-registered futures sign for H2 fails on development data. The holdout is
  untouched, so H2 may still be revised before `prereg-v1` is tagged (owner's decision; if
  it changes, the pre-registration should say it changed after the development run).
* Large-trade reversal: IC ~0.01.
* Strategy search: 36/40 variants positive gross, 0/40 net; best net daily Sharpe -0.26, DSR 0.
* C module: 5-8x faster than the NumPy reference, about the same as polars; stays optional.

## Open items for the owner

- [ ] GitHub Actions is blocked by an account billing lock; CI passes locally (`make lint test`)
- [ ] Re-verify fees on the freezing day, then `git tag prereg-v1`
- [ ] Read the Binance Vision Terms of Use; record the decision in README
- [ ] Create `vol-forecast-hedge-lab`
