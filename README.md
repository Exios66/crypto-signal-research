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
uv sync --locked           # Python 3.12 + pinned dependencies (uv.lock)
make all                   # data -> spreads -> features -> eval -> search -> report
make check                 # lint + test suite
```

Data goes to `$QDATA_ROOT` (default `~/quant-data/`), **outside** this repo. Generated
tables, figures and `results/summary.md` go to [`results/`](results/). Methods and
engineering decisions: [`docs/methodology.md`](docs/methodology.md).

## Data and licences

Code: MIT (see `LICENSE`).
Contains data from Binance Vision, CC BY-NC-SA 4.0. Charts and tables derived from
that data carry the same licence. No raw data is stored in this repository.
