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
- [ ] 3: data-quality report on the full window; fix gaps and duplicates  *(code done; run `make data`)*
- [ ] 4: 1-second bars and labels  *(code + tests done; run `make features`)*
- [ ] 5: write and tag the pre-registration  *(draft in PREREGISTRATION.md; fees + spread TODO)*
- [ ] 6: flow features and tests  *(implemented + tested; review)*
- [ ] 7: basis and large-trade features  *(implemented + tested; review)*
- [ ] 8: purged walk-forward splits and leakage tests  *(implemented + tested; review)*
- [ ] 9: univariate results on development days  *(`make eval` produces the table)*
- [ ] 10: ridge model, IC and hit-rate tables
- [ ] 11: cost-aware backtest and accounting test  *(engine + accounting tests done; strategy search loop TODO)*
- [ ] 12: variant log, deflated Sharpe, robustness cuts  *(runs.csv + DSR done; robustness TODO)*
- [ ] 13: open the holdout once; record the result  (`make holdout`, after `prereg-v1`)
- [ ] 14: figures and the case study page  *(4 chart functions drafted in `figures.py`)*
- [ ] 15: README, one-command rerun, PR to the portfolio site

## Tests that must pass

- [x] `test_no_leakage`: shuffled labels leave features unchanged; scrambling the future leaves past features unchanged
- [x] `test_cv`: no training label window overlaps a test day; embargo respected
- [x] `test_metrics`: IC and hit rate match hand values; Newey-West matches statsmodels
- [x] `test_backtest`: cash + units x price reconciles every step; zero signal is exactly zero
- [x] `test_dsr`: reproduces a hand-worked example
