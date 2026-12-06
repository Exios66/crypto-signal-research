# crypto-signal-research

**Do order-flow imbalance, the futures-spot basis, or reversal after large trades predict
BTC and ETH returns over 1 second to 5 minutes, out of sample and after trading costs?**

A pre-registered market-microstructure study on Binance spot and USD-M perpetual
futures: 333 million trades over 60 days aggregated to 1-second bars, purged walk-forward
validation, a fixed strategy budget with a deflated Sharpe ratio, and a 20-day holdout
that the code refused to open until the plan was frozen. One command rebuilds every
number from raw downloads.

## Findings

Confirmatory results are from the holdout (2026-11-16 to 2026-12-05), opened once after
the plan was frozen at tag `prereg-v1`.

| | Holdout result |
|---|---|
| **Short-horizon returns are predictable, out of sample** | Ridge on six features: mean daily Spearman IC **+0.17 (BTC) and +0.19 (ETH) at 5 s on spot**, +0.04 to +0.06 on futures (development days: +0.22, +0.20). Holdout and development ICs correlate 0.83 across all spot cells. |
| **Futures lead spot** (H4) | **Supported.** A rich future predicts spot rising (IC +0.15 to +0.24 at 1–5 s) in both symbols at every horizon; a model-free lead-lag of 1-second returns agrees. |
| **Order flow continues** (H1) | **Supported** in all four imbalance windows. |
| **Large trades partly reverse** (H3) | **Supported**, but small (IC ≤ 0.04), and absent in BTC futures. |
| **The basis mean-reverts on futures** (H2) | **Rejected, wrong sign**: a rich future keeps rising slightly. The gap closes through spot catching up. |
| **None of it pays a taker** | Gross edge ≈ **1–4 bp per trade** vs. a round-trip cost of 10 bp (futures) to 20 bp (spot). 0 of 60 pre-registered variants profit after costs on development days. The frozen best variant loses **46 bp a day net** on the holdout. |

![Pre-registered hypotheses on the holdout](results/figures/holdout_hypotheses.png)

The edge is statistically robust, replicates out of sample and is worth about one tick.
It belongs to liquidity providers, not to a strategy paying the taker fee. Full write-up,
with 15 figures: **[`docs/report.md`](docs/report.md)**. All tables:
[`results/summary.md`](results/summary.md).

*Disclosure:* after the holdout run, a bug that applied the registered sign twice in the
verdict code was found and fixed. It had reversed the H2 and H3 verdicts. The rule is
unchanged, and the fix is documented in
[`PREREGISTRATION.md`](PREREGISTRATION.md) §10 and the report's section 6.

## How the study guards against fooling itself

| Risk | Guard |
|---|---|
| Look-ahead | A bar stamped `t` is acted on at `t+1s`; tests scramble every trade after a cut and require all earlier features to be bit-for-bit unchanged, for both the reference and the production build. |
| Overlapping labels | Walk-forward by day with purging and a 300 s embargo; every fold is re-verified, and a planted leak must be caught. |
| Correlated samples | ICs per day; intervals from a bootstrap over days, not over ~3 M autocorrelated seconds. |
| Bid-ask bounce | Every model is also scored with entry delayed one bar. |
| Specification search | Hypotheses, signs and a 60-variant grid declared before the search; every variant logged to `results/runs.csv`; the 61st is refused; the best Sharpe is deflated. |
| Peeking at the test set | Holdout days raise `HoldoutLocked` unless tag `prereg-v1` exists, `CSR_OPEN_HOLDOUT=1` is set and the study window matches the tagged config. |
| Bad data | SHA-256 verification of every file, explicit outage masking, per-day quality report. |
| Accounting errors | `cash + units × price` reconciled at every step; zero signal costs exactly zero. |

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and about 15 GB of disk for all 60 days (raw zips, Parquet and derived tables).

```bash
uv sync --locked
```

```bash
make all      # data -> spreads -> features -> eval -> search -> report  (about 40 min)
```

```bash
make holdout  # the single holdout run; refused unless tag prereg-v1 exists  (about 20 min)
```

```bash
make check    # ruff + 92 tests on synthetic data (about 20 s)
```

Raw data and derived tables go to `$QDATA_ROOT` (default `~/quant-data/`), never into
the repository. `make help` lists every step; each runs on its own
(`uv run csr <step>`).

## Repository layout

```
PREREGISTRATION.md     hypotheses, metrics, success rule, strategy grid, costs (frozen at prereg-v1)
configs/study.toml     every setting: window, horizons, features, CV, metrics, search, costs
docs/report.md         the research write-up
docs/methodology.md    implementation and engineering decisions, at audit level
results/               generated outputs: summary.md, CSV tables, figures/, runs.csv
src/qdata/             data layer: verified downloads, Parquet conversion, DuckDB catalog
src/csr/               the study
  config.py              study config and the holdout lock
  bars.py, labels.py     1-second bars, forward returns, outage flags
  features/              flow imbalance, basis, large-trade decay; the feature-table build
  cv.py, models.py       purged walk-forward splits; sign rule and ridge
  metrics.py             Spearman IC, block bootstrap, Newey-West
  evaluate.py            walk-forward predictions and IC tables
  backtest.py, costs.py  cost-aware P&L with an accounting identity; spread estimators
  strategy.py, dsr.py    the 60-variant search and the deflated Sharpe ratio
  robustness.py          volatility-regime cut
  analysis.py            descriptive extras: futures-spot lead-lag, break-even cost, daily activity
  report.py, figures.py  results/summary.md and every chart
  pipeline.py            the command-line steps behind the Makefile
tests/                 92 tests: leakage, purging, metrics, accounting, DSR, parsing, end to end
```

## Data and licence

Code: MIT ([`LICENSE`](LICENSE)). Contains data from Binance Vision, CC BY-NC-SA 4.0;
charts and tables derived from it carry the same licence. No raw data is stored in this
repository. Non-commercial research: no trading signals are offered to others.
