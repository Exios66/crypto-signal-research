# Methodology and engineering decisions

The pre-registered plan is [`PREREGISTRATION.md`](../PREREGISTRATION.md); every setting
below is in [`configs/study.toml`](../configs/study.toml) and is frozen with it at tag
`prereg-v1`. This document records *how* the plan is implemented and why, at the level
of detail needed to audit a number.

- [1. Data layer](#1-data-layer-srcqdata)
- [2. Time conventions: the leakage contract](#2-time-conventions-the-leakage-contract)
- [3. Features](#3-features)
- [4. Cross-validation](#4-cross-validation)
- [5. Models and prediction metrics](#5-models-and-prediction-metrics)
- [6. Strategy, costs and the search correction](#6-strategy-costs-and-the-search-correction)
- [7. Robustness](#7-robustness)
- [8. Holdout lock](#8-holdout-lock)
- [9. Reproducibility and tests](#9-reproducibility-and-tests)

---

## 1. Data layer (`src/qdata/`)

A small, study-independent package for Binance Vision public data.

**Source files.** Spot and USD-M futures publish daily and monthly zips of `aggTrades`,
`trades` and `klines`, each with a `.CHECKSUM` file beside it:

```
https://data.binance.vision/data/spot/{daily|monthly}/aggTrades/<S>/<S>-aggTrades-<PERIOD>.zip
https://data.binance.vision/data/futures/um/{daily|monthly}/aggTrades/<S>/<S>-aggTrades-<PERIOD>.zip
https://data.binance.vision/data/{spot|futures/um}/{daily|monthly}/klines/<S>/<I>/<S>-<I>-<PERIOD>.zip
```

| Stage | Decision | Why |
|---|---|---|
| Location | `$QDATA_ROOT` (default `~/quant-data/`) with `raw/`, `parquet/`, `derived/` | outside the repository; the licence forbids re-hosting raw files |
| Integrity | SHA-256 against the published `.CHECKSUM` (same check as `shasum -a 256 -c`); download to `.part`, rename only after it verifies; files on disk re-hashed on every run | a zip on disk has always been verified; bit rot is caught |
| Network | 4 retries with exponential backoff, covering transfers cut off mid-way; a file that still fails is reported, not raised; no `.part` file survives | one flaky file must not abort a 300-file run, and must not pass silently either (`make data` fails if any file is missing) |
| Parsing | CSV read from the zip in memory (never extracted); a first field that is not an integer marks a header row; columns assigned by position and checked by count | spot files have no header, futures files do; header spellings differ from the documentation |
| Time | integer epochs normalised to UTC nanoseconds **per value by magnitude** (`< 1e14` ms, `< 1e17` µs, else ns) | spot switched to microseconds in 2025, futures are milliseconds; no date-based switch to get wrong |
| Trade sign | `side = -1` when `is_buyer_maker` is true | the seller crossed the spread |
| Storage | de-duplicated on the trade id, zstd Parquet partitioned `market=/symbol=/date=`; a daily zip keeps only rows dated to its own day | a stray post-midnight row cannot create, and then block, the next day's partition |
| Catalog | one DuckDB view per dataset over the partitions; identifiers and paths quoted | `SELECT … FROM aggTrades WHERE symbol = 'BTCUSDT'` |
| Quality | per market/symbol/day: rows, gaps > 60 s, duplicate ids, consecutive-trade jumps > 5%; gaps and jumps across midnight count on the later day | [`results/data_quality.md`](../results/data_quality.md) |

The quality report found one real event in the development window: a 27-minute USD-M
futures outage on 2026-10-27 (00:02:46–00:30:05 UTC) on both symbols. It is handled by
the `stale` flag below, not by deleting data.

## 2. Time conventions: the leakage contract

- A bar stamped `t` covers trades in `[t, t+1s)`. Its values are known at `t+1s`, which
  is when a decision on row `t` is made and filled (at the bar's last price).
- Empty seconds are kept: volumes 0, `last` and `vwap` carry the previous price. The
  last price and last trade time are carried across midnight.
- A bar is `stale` when no trade has printed for more than 60 s. Labels whose window
  touches a stale bar are null, `basis_z` is null when either leg is stale, and the
  strategy never enters on a stale bar.
- Label: `ret_h(t) = log last[t+h] − log last[t]`, information window `(t+1s, t+(h+1)s]`,
  so `label_end = t + (h+1)s`.
- Robustness label (pre-registered): `ret_h_skip1(t) = log last[t+1+h] − log last[t+1]`,
  entry one bar later, so a feature cannot score by predicting the bid-ask bounce of the
  trade that set `last[t]`.
- Every feature on row `t` uses only bars stamped `≤ t`. Tested three ways
  ([`tests/test_no_leakage.py`](../tests/test_no_leakage.py)): shuffled labels leave
  features identical; scrambling all trades after a cut leaves every earlier feature row
  bit-for-bit unchanged, for the reference implementation **and** for the production
  day-by-day build.

## 3. Features

| Feature | Definition | Registered sign |
|---|---|---|
| `flow_<w>s`, w ∈ {1, 5, 30, 60} | `(Σ buy vol − Σ sell vol) / Σ vol` over the `w` bars ending at `t`; 0 when no bar in the window traded (detected with an integer count, since rolling float sums leave ~1e-17 residues) | + (H1: continuation), both markets |
| `basis_z` | `basis = log fut_last − log spot_last`, z-scored over 3600 bars (≥ 600), null when the rolling std is 0 or either leg is stale | − on futures returns (H2: a rich future cheapens); + on spot returns (H4: futures lead spot) |
| `large_rev` | threshold = 99.9th percentile of trade size on the **previous UTC day**; `x_t` = Σ side of trades at or above it in bar `t`; `f_t = e^{−1/60} f_{t−1} + x_t` (exact recursion via `scipy.signal.lfilter`); null on the first day of data | − (H3: reversal), both markets |

Features are built day by day and concatenated so rolling windows and the decay run
across midnight. The holdout build uses the last development day as warm-up.

## 4. Cross-validation

Purged walk-forward by day (López de Prado, 2018, ch. 7):

- Expanding window; the first test day follows 5 training days, so 35 development days
  are scored out of sample.
- A training row is dropped if `[t, label_end]` meets `[test_start − 300 s, test_end + 300 s)`
  (purge plus an embargo equal to the longest horizon). Without it, a row at 23:58 with
  a 300 s label would train on the first minutes of the test day.
- Test rows whose label runs past the end of the test day are dropped, so each test day
  stands alone.
- `check_fold` re-verifies every fold; the tests plant a leak and check it is caught.

## 5. Models and prediction metrics

- `SignModel`: prediction = registered sign × feature (nothing is fitted, so nothing can
  overfit). Its IC is therefore already oriented: positive means the feature works in the
  registered direction, whatever that sign is.
- `RidgeModel`: StandardScaler + Ridge (α = 1) on all six features, fitted on complete
  training rows only; it predicts NaN for rows with a missing feature.
- **Spearman IC per day**, then the mean over test days. Average ranks for ties; NaN for
  fewer than 3 points or constant input.
- **95% interval:** moving-block bootstrap over days (block = 1 day, 10,000 replications,
  fixed seed), percentile interval. Days, not seconds, are the independent unit:
  1-second rows within a day are heavily autocorrelated.
- **Newey-West t** of the daily IC series (Bartlett kernel, 5 lags; matches statsmodels HAC).
- **Hit rate** over rows where prediction and outcome are both non-zero.
- **Verdict** (`report.verdict`, PREREGISTRATION.md §6): success when the interval lies
  above zero, *wrong sign* when it lies below, for every model. The sign is never applied a
  second time; `tests/test_report.py` pushes features with a known direction through a
  sign model to a verdict. (An earlier version did apply it twice; see the deviations in
  the pre-registration.)

## 6. Strategy, costs and the search correction

**Grid** (60 variants, the whole budget): ridge × horizon {1, 5, 30, 60, 300 s} ×
entry threshold {90th, 99th, 99.9th percentile of |prediction|} × market × symbol.

**Rule.** On test day k the threshold is the chosen quantile of |prediction| over all
*earlier* out-of-sample days (never training-set or same-day information; the first test
day has no history and is not traded). When flat and |prediction| exceeds it on a
non-stale bar, take the sign, hold `h` bars, then re-check. Each day is traded on its
own and closed at the end of the day.

**Accounting.** One unit of quote notional per trade, sized at entry, filled at the
bar's last price. Cost per fill = `|Δunits| × price × (taker fee + half spread)`, paid
on entry and exit. The identity `cash_t = cash_{t−1} − Δunits·p_t − cost_t`,
`equity_t = cash_t + units_t·p_t` is checked at every step in
[`tests/test_backtest.py`](../tests/test_backtest.py); the backtest refuses NaN costs.

**Costs.** Regular-tier taker fees (spot 10 bp, USD-M futures 5 bp; sources and access
date in the pre-registration) plus a half spread estimated from trades alone (no quote
data):

- *Bounce* (primary): for consecutive aggTrades of opposite side < 100 ms apart,
  `p_buy − p_sell` estimates the quoted spread; half spread = ½ × median, as a fraction
  of price; median over development days.
- *Roll (1984)* (cross-check): `√(−cov(Δp_t, Δp_{t−1}))` per price.

For BTC and ETH the half spread is a fraction of a basis point (about one tick), so the
fee dominates the cost. Every variant is also scored gross and at **twice** the cost.

**Search correction.** Every variant is appended to [`results/runs.csv`](../results/runs.csv);
the code refuses a 61st distinct variant. The best variant's daily Sharpe is deflated
(Bailey and López de Prado, 2014) with `N` = distinct variants tried and `V` = variance
of their daily Sharpes:

$$SR_0 = \sqrt{V}\left[(1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac{1}{N}\right) + \gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{N e}\right)\right]$$

$$DSR = \Phi\!\left(\frac{(\widehat{SR} - SR_0)\sqrt{T-1}}{\sqrt{1 - \gamma_3\,\widehat{SR} + \tfrac{\gamma_4 - 1}{4}\,\widehat{SR}^2}}\right)$$

with `T` test days, skew `γ₃` and raw kurtosis `γ₄` of the daily returns, and Euler's
constant `γ ≈ 0.5772`. The implementation reproduces a hand-worked example
([`tests/test_dsr.py`](../tests/test_dsr.py)).

## 7. Robustness

All pre-registered, all computed on development days by `make eval` / `make search`:

| Cut | Where |
|---|---|
| by day | `results/dev_daily_ic.csv` |
| by day-volatility tercile (realized vol of 1-minute returns, ranked within symbol × market) | `results/dev_ic_by_vol.csv` |
| BTC vs ETH, spot vs futures | every table is split by symbol and market |
| entry delayed one bar (bid-ask bounce) | `label = ret_skip1` rows of `results/dev_ic.csv` |
| costs doubled | `*_net_2x` columns of `results/dev_strategy.csv` |

**Complementary analyses** (`src/csr/analysis.py`; not pre-registered, descriptive, and
never fed back into a model, threshold or variant choice):

| Analysis | Definition | Output |
|---|---|---|
| Daily activity | trades, notional and the longest gap between trades per market and day, one Parquet partition at a time | `results/daily_activity.csv` |
| Lead-lag | `corr(r_fut[t], r_spot[t+k])` of 1-second log returns for k = −10..+10 s, per day then averaged; seconds touching a stale bar are dropped. Mass at k > 0 means futures move first: a model-free check of H4 (cf. Hasbrouck, 1995) | `results/lead_lag.csv` |
| Break-even cost | `Σ gross P&L / Σ traded notional` per variant: exact, because the cost of a variant is traded notional × one-way cost rate | `results/<segment>_break_even.csv` |
| Development vs holdout | every model × horizon × cell's holdout IC plotted against its development IC; hypothesis verdicts side by side | `results/summary.md`, `figures/dev_vs_holdout_ic.png` |

## 8. Holdout lock

- Holdout days are those of the repository's own `configs/study.toml`, whatever config
  is loaded, so a custom `--config` cannot relabel them as development days.
- Every loader and pipeline step raises `HoldoutLocked` for a holdout day unless git tag
  `prereg-v1` exists **and** `CSR_OPEN_HOLDOUT=1` is set **and** the `[window]` section
  matches the tagged version; any other changed section is logged as a deviation.
- `make data` downloads and reports development days only; `make holdout` is the single
  run that opens the rest. It was run once, on 2026-12-06, after commit `a70eb34` (tag
  `prereg-v1`) had been pushed.

## 9. Reproducibility and tests

- `uv.lock` pins every dependency; `.python-version` = 3.12; bootstrap seeds come from
  the config.
- `make all` rebuilds every development number from raw downloads; `make check` runs
  ruff and the test suite. Tests use synthetic data only and run in about 20 seconds.

| Test file | What must hold |
|---|---|
| `test_no_leakage.py` | features never read the future (reference and production builds) |
| `test_cv.py` | no training label window meets an embargoed test day; a planted leak is caught |
| `test_metrics.py` | IC and hit rate match hand values; Newey-West matches statsmodels |
| `test_backtest.py` | cash + units × price reconciles every step; zero signal costs exactly zero |
| `test_dsr.py` | reproduces a hand-worked deflated Sharpe |
| `test_report.py` | the success rule: a feature with a known direction reaches the right verdict for either registered sign; the 2-horizons-in-3-of-4-cells rule |
| `test_pipeline_smoke.py` | features → eval → search → report end to end; the holdout run scores holdout days only and is refused while locked |
| `test_analysis.py` | the lead-lag estimator recovers a planted 2-second lead; break-even cost equals the cost when net P&L is zero |
| `test_download.py`, `test_to_parquet.py`, `test_catalog.py` | checksums, retries, header and unit detection, own-date partitions, SQL quoting |

## References

- Bailey, D. H. and López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management* 40(5).
- Cont, R., Kukanov, A. and Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics* 12(1).
- Hasbrouck, J. (1995). One security, many markets: determining the contributions to price discovery. *Journal of Finance* 50(4).
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. Ch. 7.
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3).
- Roll, R. (1984). A simple implicit measure of the effective bid-ask spread. *Journal of Finance* 39(4).
- Binance Vision public data: <https://github.com/binance/binance-public-data>.
