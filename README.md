# crypto-signal-research

**Question.** Do order-flow imbalance, the futures-spot basis, or reversal after
large trades predict BTC and ETH returns over 1 second to 5 minutes, out of
sample and after trading costs?

**Result.** Not yet: the study is being built. The plan is pre-registered in
[`PREREGISTRATION.md`](PREREGISTRATION.md) and will be frozen at git tag
`prereg-v1` before any holdout day is read. The holdout result will be reported
whatever it shows.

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
| Walk-forward IC tables | `make eval` | `results/dev_ic.csv` |
| Figures | `make report` | `site/figures/` |
| Holdout, once, after `prereg-v1` | `make holdout` | `results/holdout_ic.csv` |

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
  backtest.py          cost-aware strategy P&L
  dsr.py               deflated Sharpe ratio
  runs.py              variant log + budget
  figures.py           every chart on the site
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
