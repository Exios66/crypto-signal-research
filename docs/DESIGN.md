# Design: crypto signal research study and volatility lab

Source plan: "Researcher project build plans", 2026-12-06. The ranking and reasoning
behind the choice of projects live in the separate doc "Quant firm portfolio
projects: ranked plans". This file holds the whole design: the plan as written
(sections 1–7) and the engineering decisions made while building it (section 8).
Progress is ticked in [`PLAN.md`](PLAN.md); the frozen study plan is
[`../PREREGISTRATION.md`](../PREREGISTRATION.md).

**Scope and budget.** Start with the crypto signal research study (Project A):
about 15 working sessions over three weeks, $0, all on the Mac mini. The
volatility forecasting and hedging lab (Project B) reuses A's data layer and takes
about 12 sessions.

---

## 1. Setup before session 1

- Two public GitHub repos: `crypto-signal-research` and `vol-forecast-hedge-lab`. Code licence MIT.
- Python 3.12 with uv; packages: duckdb, polars, pyarrow, numpy, scipy, statsmodels,
  arch, scikit-learn, matplotlib, pytest, requests. Optional later: lightgbm.
- A data folder outside both repos (e.g. `~/quant-data/`), listed in `.gitignore`.
  The Binance licence forbids hosting the raw files, so they never go in git.
- Read the Binance Vision Terms of Use once, then decide that the portfolio counts
  as non-commercial use.

## 2. Shared data layer (`src/qdata/`, used by both projects)

Built once in Project A; Project B imports it.

### Files

From the Binance public data repository: spot and USD-M futures publish `trades`,
`aggTrades` and `klines` (intervals 1s to 1mo) as daily and monthly zip files, each
with a `.CHECKSUM` file beside it. Paths (confirmed on data.binance.vision, 2026-12-06):

```
https://data.binance.vision/data/spot/{daily|monthly}/aggTrades/<S>/<S>-aggTrades-<PERIOD>.zip
https://data.binance.vision/data/futures/um/{daily|monthly}/aggTrades/<S>/<S>-aggTrades-<PERIOD>.zip
https://data.binance.vision/data/{spot|futures/um}/{daily|monthly}/klines/<S>/<I>/<S>-<I>-<PERIOD>.zip
```

`<PERIOD>` is `YYYY-MM-DD` (daily) or `YYYY-MM` (monthly); each zip has `<zip>.CHECKSUM`.

### Columns

| Dataset | Columns |
|---|---|
| Spot aggTrades | agg trade id, price, quantity, first trade id, last trade id, timestamp, buyer is maker, best price match |
| Futures aggTrades | agg trade id, price, quantity, first trade id, last trade id, timestamp, buyer is maker |
| Klines (both) | open time, open, high, low, close, volume, close time, quote volume, number of trades, taker buy base volume, taker buy quote volume, ignore |

### Gotchas coded for

- Spot timestamps from 1 January 2025 on are in **microseconds**; futures are
  **milliseconds**. Everything is normalized to UTC nanoseconds on load; a test
  checks a spot and a futures trade at the same moment land within one second.
- Some files start with a header row and some do not; detect, never assume.
  (Observed: spot files have none, futures files do.)
- "Buyer is maker" true means the seller was the aggressor, so the trade's sign is −1.

### Pipeline

1. `download.py <market> <dataset> <symbol> <start> <end>`: fetch zips, verify each
   against its `.CHECKSUM` (the check `shasum -a 256 -c` does on macOS), skip files present.
2. `to_parquet.py`: unzip, normalize types and timestamps, add side (+1/−1), write
   Parquet with zstd, partitioned `market=/symbol=/date=`.
3. `catalog.py`: a DuckDB view over all partitions, plus a data-quality report:
   rows per day, gaps longer than 60 s, duplicate ids, price jumps over 5%.

---

## 3. Project A: crypto signal research study

**Research question.** Do order-flow imbalance, the futures-spot basis, or reversal
after large trades predict BTC and ETH returns over 1 second to 5 minutes, out of
sample and after trading costs?

### Repo layout

```
crypto-signal-research/
  README.md            question, result, how to rerun in one command
  PREREGISTRATION.md   frozen plan, tagged prereg-v1 before any test data is touched
  Makefile             make data / make features / make eval / make report
  src/qdata/           shared data layer
  src/csr/bars.py      1-second bars from aggTrades
  src/csr/labels.py    forward returns per horizon
  src/csr/features/    flow.py, basis.py, reversal.py
  src/csr/cv.py        purged walk-forward splits with embargo
  src/csr/models.py    univariate and ridge models
  src/csr/metrics.py   IC, bootstrap intervals, hit rate, turnover
  src/csr/backtest.py  cost-aware strategy P&L
  src/csr/dsr.py       deflated Sharpe ratio
  src/csr/figures.py   every chart on the site
  tests/               leakage, splits, metrics, accounting
  site/index.qmd       case study page for the portfolio
```

Added while building (section 8): `config.py`, `data.py`, `evaluate.py`, `search.py`,
`robustness.py`, `runs.py`, `costs.py`, `native/` (C module), `pipeline.py`,
`configs/study.toml`, `scripts/bench_flow.py`, `docs/`.

### Data window

BTCUSDT and ETHUSDT, spot and USD-M futures, aggTrades plus 1-minute klines, 60
consecutive recent days: **2026-10-07 to 2026-12-05**.

| Segment | Days | Dates | Use |
|---|---|---|---|
| Development | 1–40 | 2026-10-07 – 2026-11-15 | build features, walk-forward tests, choose settings |
| Holdout | 41–60 | 2026-11-16 – 2026-12-05 | opened once, after the plan is frozen, never tuned on |

### Bars and labels

- 1-second bars per market: last price, volume-weighted price, buy volume, sell
  volume, trade count.
- Forward log return of the last price over 1, 5, 30, 60 and 300 seconds. Spot and
  futures each get their own labels.

### Features (frozen in the pre-registration)

1. **Flow imbalance:** (buy volume − sell volume) / total volume over 1, 5, 30, 60 s.
2. **Basis:** log(futures price) − log(spot price) each second, z-scored over a rolling hour.
3. **Large-trade reversal:** indicator for trades in the top 0.1% of size over the
   past day, signed by side, decayed over 60 seconds.

Expected signs: flow positive (continuation), basis negative on futures returns,
large-trade reversal negative.

### Pre-registration checklist

Written, committed and tagged `prereg-v1` before anything runs on the holdout:

- Hypotheses H1–H3 with expected sign and horizons
- Primary metric: mean daily Spearman IC on holdout days, block-bootstrap 95% interval by day
- Success rule: interval excludes zero with the expected sign
- Variant budget: the maximum number of feature, horizon and threshold combinations (60), counted honestly
- Cost model: current Binance base-tier taker fee (looked up on the day, cited) plus half the typical spread
- What counts as a negative result, and the promise to publish it

### Method

1. **Splits:** walk forward by day across days 1–40; train on all earlier days, test
   on the next. Purge any training row whose label window overlaps the test day;
   embargo of 300 s (the longest horizon) on both sides.
2. **Models:** each feature alone (sign and a one-variable regression), then ridge
   on all features. Nothing fancier until these are understood.
3. **Prediction metrics:** daily Spearman IC, hit rate, t-statistics with Newey-West errors.
4. **Strategy:** hold the sign of the prediction for one horizon when its size passes
   a threshold; P&L net of fees and half spread; report turnover and gross vs net.
5. **Search correction:** log every variant tried to `runs.csv`; deflated Sharpe of the best.
6. **Robustness:** by day, by volatility tercile, BTC vs ETH, spot vs futures, costs doubled.
7. **Holdout:** run once with the frozen best settings; report it whatever it shows.

### Deflated Sharpe ratio (Bailey and López de Prado, 2014)

Per-period Sharpe $\widehat{SR}$, $T$ observations, skew $\gamma_3$, kurtosis
$\gamma_4$, $N$ variants tried, variance of their Sharpes $V$, Euler's constant
$\gamma \approx 0.5772$:

$$SR_0 = \sqrt{V}\left[(1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac{1}{N}\right) + \gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{N e}\right)\right]$$

$$DSR = \Phi\!\left(\frac{(\widehat{SR} - SR_0)\sqrt{T-1}}{\sqrt{1 - \gamma_3\,\widehat{SR} + \tfrac{\gamma_4 - 1}{4}\,\widehat{SR}^2}}\right)$$

### Tests that must pass

- `test_no_leakage`: shuffling future labels leaves training features unchanged; no
  feature reads a timestamp later than its row
- `test_cv`: no training row's label window overlaps a test day; embargo respected
- `test_metrics`: IC and hit rate match hand-computed values on a toy series
- `test_backtest`: cash + position × price reconciles every step; zero signal gives exactly zero
- `test_dsr`: reproduces a hand-worked example

### Sessions

| # | Work |
|---|---|
| 1 | setup, repo, downloader with checksums |
| 2 | Parquet conversion, timestamp normalization and its test |
| 3 | data-quality report; fix gaps and duplicates |
| 4 | 1-second bars and labels |
| 5 | write and tag the pre-registration |
| 6 | flow features and tests |
| 7 | basis and large-trade features |
| 8 | purged walk-forward splits and leakage tests |
| 9 | univariate results on development days |
| 10 | ridge model, IC and hit-rate tables |
| 11 | cost-aware backtest and accounting test |
| 12 | variant log, deflated Sharpe, robustness cuts |
| 13 | open the holdout once; record the result |
| 14 | figures and the case study page |
| 15 | README, one-command rerun, PR to the portfolio site |

### Portfolio page

Written like an internal research memo: question, pre-registered plan (linked to
the tagged commit), results, what survived costs, limitations. Four charts: IC by
horizon (signal decay), holdout IC by day with intervals, gross vs net P&L, best
Sharpe before and after deflation. Credit line: "Contains data from Binance Vision,
CC BY-NC-SA 4.0"; the charts carry the same licence.

**Definition of done.** One command rebuilds every number from raw downloads; all
tests pass; the holdout result is reported whatever it shows; the page is live.

**Interview talking points.** Why purging and an embargo matter at overlapping
horizons; how many variants were tried and what deflation did to the best one; why
a real IC can still lose money after costs; what to test next with quote data.

### Optional C module (learning C)

In session 12 or after: rewrite the rolling flow-imbalance loop as a small C
function (`flow.c`, `clang -O2 -shared`), call it from Python with ctypes, check it
matches the NumPy version exactly, and benchmark both. Teaches pointers, memory and
compiling; gives the README a short performance section.

---

## 4. Project B: volatility forecasting and hedging lab

**Research question.** Which simple model forecasts BTC and ETH daily realized
volatility best out of sample, and does a better forecast turn into better
delta-hedged option P&L?

### Repo layout

```
vol-forecast-hedge-lab/
  README.md
  src/vfh/realized.py   realized variance from 5-minute returns
  src/vfh/models.py     EWMA, GARCH(1,1), HAR-RV, gradient boosting
  src/vfh/evaluate.py   QLIKE, MSE, Diebold-Mariano tests
  src/vfh/bs.py         Black-Scholes price, greeks, implied vol solver
  src/vfh/hedge.py      discrete delta-hedging simulator
  src/vfh/figures.py
  tests/
  site/index.qmd        case study page
  site/greeks.qmd       interactive greeks explorer (Observable JS)
```

### Data

1-minute spot klines for BTCUSDT and ETHUSDT from January 2021 to now (monthly
files), through A's data layer (`qdata.download spot klines <S> 2021-01-01 <end>
--freq monthly --interval 1m`). A "day" is a UTC calendar day; weekly and monthly
lags are 7 and 30 days.

### Part A: forecasting

1. Realized variance per day from the 288 five-minute log returns:
   $$RV_t = \sum_{i=1}^{288} r_{t,i}^2$$
2. Models, each refit monthly on a rolling 1,000-day window:
   - EWMA on squared daily returns, λ = 0.94
   - GARCH(1,1) on daily returns with the `arch` package
   - HAR-RV (Corsi, 2009), in logs as well as levels:
     $$RV_{t+1} = \beta_0 + \beta_d\,RV_t + \beta_w\,\overline{RV}_{t-6:t} + \beta_m\,\overline{RV}_{t-29:t} + \varepsilon_{t+1}$$
   - Gradient boosting on the same lags plus day-of-week (optional)
3. Evaluation on the last 365 days only: QLIKE (robust to noise in realized
   variance) and MSE, then Diebold-Mariano tests with HAC errors for each pair.
   $$\text{QLIKE}_t = \frac{RV_t}{h_t} - \ln\frac{RV_t}{h_t} - 1$$

### Part B: pricing and hedging

1. Black-Scholes price and greeks from scratch; implied-vol solver with Newton steps
   and a bisection fallback.
2. Tests: put-call parity, greeks against finite differences, the solver recovering
   the vol it was priced with across strikes and maturities.
3. Simulated hedging: sell a 30-day ATM call priced at implied vol σi, hedge along
   GBM paths with realized vol σr, rebalancing every 1 h, 4 h and 1 day, with and
   without proportional costs. Show P&L tracks ½ Γ S² (σr² − σi²) dt and how hedge
   frequency trades error against cost.
4. Real paths: repeat on rolling 30-day windows of real BTC prices. Real option
   quotes are not used (their terms were not found), so the option is priced at a
   reference vol, the trailing 30-day realized vol, stated plainly on the page.
5. Link: test whether each model's forecast minus the reference vol predicts the
   hedged P&L of a short option.

### Tests that must pass

- Realized variance on a synthetic series with known variance is within tolerance
- Every forecast at day t uses data up to day t − 1 only
- Put-call parity and finite-difference greeks within 1e-6
- Hedging P&L with continuous-like rebalancing and σr = σi averages near zero

### Sessions

1 klines + realized variance and its test · 2 EWMA and GARCH with rolling refits ·
3 HAR-RV in levels and logs · 4 QLIKE, MSE, Diebold-Mariano; results table ·
5 Black-Scholes, greeks, solver and tests · 6 simulated hedging · 7 hedge frequency
and cost study · 8 real-path hedging · 9 forecast-to-P&L link · 10 figures ·
11 greeks explorer in Observable JS · 12 write-up, README, PR to the portfolio site.

**Portfolio page:** loss by model with Diebold-Mariano results, forecast vs
realized, hedged P&L against realized minus implied variance, hedge-frequency
trade-off, the interactive greeks explorer.

**Definition of done.** One command reproduces every table; forecasts provably use
only past data; the real-option-quote limitation is stated on the page.

**Interview talking points.** Why QLIKE instead of MSE for variance forecasts; why
HAR is hard to beat; where hedging P&L comes from and why gamma and theta trade off.

---

## 5. Go engine and the C path

The event-driven research engine (Plan 4 in the ranking doc) stays in Go: replay
of A's Parquet events, a price-time priority matching engine, and Project A rerun
through it. C comes in as learning steps tied to real work: first the optional C
module in Project A, then, as a stretch, the engine's order-book inner loop
rewritten in C and called from Go with cgo, benchmarked against pure Go.

## 6. Licence reminders

- Never commit Binance raw files or Parquet copies.
- Credit Binance Vision on every page that uses its data; derived charts carry CC BY-NC-SA 4.0.
- Keep the pages free of ads, paid content and trading signals offered to others.

## 7. Sources

- Binance public data repository (datasets, columns, microsecond spot timestamps, checksums)
- Binance Vision Terms of Use
- Methods (cited from memory in the plan): Bailey and López de Prado (2014) deflated
  Sharpe ratio; Corsi (2009) HAR-RV; Diebold and Mariano (1995); Cont, Kukanov and
  Stoikov (2014) order flow imbalance; López de Prado (2018) purged cross-validation;
  Roll (1984) implied spread.

---

## 8. Engineering decisions (as built)

These fill gaps the plan left open. Settings live in `configs/study.toml` and are
frozen with the pre-registration; anything changed after `prereg-v1` is logged
under "Deviations" in `PREREGISTRATION.md`.

### 8.1 Data layer

| Decision | Choice | Why |
|---|---|---|
| Data root | `$QDATA_ROOT`, default `~/quant-data/` (`raw/`, `parquet/`, `derived/`) | outside the repo; one env var for both projects |
| Market names | `spot`, `futures` (= USD-M, URL prefix `futures/um`) | short partition names |
| Checksum | Python `hashlib` SHA-256, same check as `shasum -a 256 -c`; download to `.part`, rename only after it verifies | a file that exists has been verified; portable to Linux CI |
| Missing days | 404 is reported as `missing`, not an error | days not yet published |
| Retries | 5 attempts, exponential backoff, covering the whole transfer (a body cut off midway is retried); other 4xx fail at once; responses always closed, `.part` always removed | flaky networks; no half-written files |
| Per-file isolation | one failed file is recorded as `failed`; the rest still download; `make data` exits non-zero at the end | a bad night should not cost the whole run |
| Daily zip scope | a daily zip writes only rows dated to its own day | a stray next-day row would otherwise make the next zip look converted |
| Timestamp unit | inferred per value from magnitude (`<1e14` ms, `<1e17` µs, else ns) | no date-based switch to get wrong; mixed files still work |
| Header | a first field that is not an integer means a header | spot has none, futures has one |
| Column names | assigned by position, checked by count | header spellings differ from the docs |
| Booleans | case-insensitive `"true"` | spot `True`, futures `false` |
| Zips | read the single CSV member in memory; never extracted to disk | untrusted archives |
| Dedup | `unique` on the trade id (open time for klines) before writing | repeated rows across files |
| Kline folders | `klines_<interval>` (e.g. `klines_1m`) | intervals side by side |
| DuckDB | one view per dataset folder, hive partitioning, `date` typed DATE | `SELECT … FROM aggTrades WHERE symbol=…` |
| Quality report | computed one day at a time (a window over 40 days of trades ran out of memory), carrying the previous day's last trade so gaps and jumps across midnight count on the later day; `make data` reports development days only | memory; the holdout stays unseen |

### 8.2 Time conventions (the leakage contract)

- A bar stamped `t` covers trades in `[t, t+1s)`; its values are known at `t+1s`,
  which is when a decision on row `t` is made.
- Empty seconds are kept: volumes 0, `last` and `vwap` carry the previous price, seeded
  from the previous day's last trade so nothing resets at midnight.
- **Stale bars:** no trade for more than 60 s (or none yet). A label is null if any bar
  from its start to its end is stale; `basis_z` is null if either market is stale.
  Found on development data: USD-M futures outage, 2026-10-27 00:02:46-00:30:05 UTC.
- **Skip-one-bar label** `ret_<h>s_skip1 = log last[t+1+h] - log last[t+1]` for the
  bid-ask-bounce robustness check (the last trade of bar t prints at bid or ask).
- Label: `ret_h(t) = log last[t+h] − log last[t]`; its information window is
  `(t+1s, t+(h+1)s]`, so `label_end = t + (h+1)s`.
- Every feature on row `t` uses only bars stamped `≤ t`. Tested two ways: shuffled
  labels leave features identical; scrambling all data after a cut leaves every
  feature row before the cut bit-for-bit unchanged.

### 8.3 Features

| Feature | Exact definition |
|---|---|
| `flow_<w>s` | rolling sums over the `w` bars ending at `t`; 0 when no bar in the window had volume (detected with an integer count, because rolling float sums leave ~1e-17 residues) |
| `basis`, `basis_z` | `log fut_last − log spot_last`; z-score over 3600 bars, at least 600, null when std is 0 |
| `large_rev` | threshold = 99.9th percentile (linear interpolation) of trade quantity on the **previous UTC day**; `x_t` = sum of side over trades at or above it in bar `t`; `f_t = e^{-1/60} f_{t-1} + x_t` (exact recursion via `scipy.signal.lfilter`); null on the first day of data |

Features are built day by day (bars, large-trade counts), then concatenated so
rolling windows and the decay run across midnight. The holdout build uses the last
development day as warm-up.

### 8.4 Cross-validation

- Expanding walk-forward by day; first test day after `min_train_days = 5`.
- A training row is dropped if `[t, label_end]` meets `[test_start − 300 s, test_end + 300 s)`.
- Test rows whose label runs past the end of the test day are dropped, so each test
  day stands alone.
- `check_fold` re-verifies every fold; the tests also check it catches a planted leak.

### 8.5 Models and metrics

- `SignModel`: prediction = pre-registered sign × feature (no fitting). The basis sign
  model runs on futures only, where H2 is registered.
- `UnivariateOLS` for every feature (exploratory: the sign is learned); `RidgeModel` (StandardScaler + Ridge, α = 1) fitted on complete
  training rows only; it predicts NaN if too few complete rows (e.g. a feature still
  warming up).
- Spearman IC with average ranks for ties, NaN for < 3 points or constant input.
- Block bootstrap: moving blocks of days (block 1 = days resampled iid), percentile
  interval, fixed seed.
- Newey-West: Bartlett kernel, `lags = 5`, matches statsmodels HAC (no small-sample correction).
- Hit rate counts only rows where prediction and outcome are both non-zero.

### 8.6 Strategy, costs and search

Grid (`configs/study.toml` [search.grid]): ridge × 5 horizons × quantiles {0.99, 0.999}
× 2 markets × 2 symbols = 40 variants, budget 60. Outputs: `results/dev_search.csv`
(gross / net / 2×-cost Sharpe, turnover), `dev_search_daily.csv`, `dev_dsr.json`,
`runs.csv`. The holdout trades only the frozen best variant, with thresholds seeded
from development out-of-sample predictions.

- Rule: when flat and `|pred| > threshold`, take `sign(pred)` and hold `h` bars, then re-check.
- Position sized to 1 unit of notional at entry; fills at the bar's last price;
  cost per trade = `|Δunits| × price × (taker fee + half spread)`; the book is
  closed at the end. Identity checked every step:
  `cash_t = cash_{t−1} − Δunits·p_t − cost_t`, `equity_t = cash_t + units_t·p_t`.
- Threshold for test day k = a pre-declared quantile of `|pred|` over **earlier**
  out-of-sample days only (no training-set or same-day information).
- Costs: taker fee (spot 0.10%, USD-M 0.05% for the regular tier; re-verify and cite
  on freezing day) plus half spread measured on development days (8.7). The backtest
  refuses NaN costs.
- Variant log `results/runs.csv`: one key per model × feature × horizon × threshold
  × market × symbol; the 61st distinct variant raises `BudgetExceeded`. DSR uses N =
  distinct variants and V = variance of their latest daily Sharpes.

### 8.7 Half-spread estimate (no quote data)

- Primary, "bounce": consecutive aggTrades of opposite side less than 100 ms apart;
  `p_buy − p_sell` ≈ quoted spread; half spread = ½ median, as a fraction of price.
- Cross-check: Roll (1984), `√(−cov(Δp_t, Δp_{t−1}))` per price.
- Measured per market and symbol on development days only.

### 8.8 Holdout lock

- `Study.holdout_days`, `csr.data` loaders and every pipeline step raise
  `HoldoutLocked` unless git tag `prereg-v1` exists **and** `CSR_OPEN_HOLDOUT=1`.
- "Holdout" means the days of the repository's own `configs/study.toml`, whatever
  config is loaded, so a custom `--config` cannot relabel them as development.
- With the tag present, the `[window]` section must equal the tagged one; other changed
  sections are logged as warnings (to be listed under Deviations).
- `make data` fetches development days only; `make holdout` fetches the holdout, trains
  on every earlier day, tests on the 20 holdout days and trades the frozen variant.

### 8.9 Optional C module

- `src/csr/native/flow.c`: the rolling flow imbalance with each window summed oldest
  first, the same order of additions as `flow_imbalance_np`, so they agree bit for bit
  (tested). Built with `make native` (`cc -O2 -shared -fPIC`), loaded with ctypes;
  arrays are made contiguous float64 before the pointer is handed over. No
  `-ffast-math`: it would let the compiler reorder the sums.
- `make bench` times polars (the pipeline's path), NumPy and C on 3,456,000 bars.

### 8.10 Review sweep (2026-12-06 to 2026-12-10)

An independent review of the first commit found and this branch fixed: a holdout path
that tested no holdout rows; a config-based way around the holdout lock; a downloader
that stopped on one bad file and left partial files; a Parquet conversion that could
skip a day; the H2 sign applied to spot; no bounce check; prices not carried across
midnight; and tests that did not cover the pipeline's own large-trade path.

### 8.11 Bot review of PR #1 (CodeRabbit, CodeAnt)

31 inline comments, triaged one by one. Already fixed by later commits: holdout
evaluation, OLS models, midnight carry, retried transfers, NaN cost test. Fixed in
response: holdout calendar fixed in code (`CANONICAL_WINDOW`) and checked against
the tagged, working-tree and loaded configs; a missing tagged config keeps the
holdout locked; downloads re-hashed before skipping and the checksum marker written
last; conversion limited to the segment's dates; stale bars judged at decision time;
full-precision variant keys, a file lock on `runs.csv`, latest-run-wins Sharpe
variance; NaN DSR on short samples; `make all` ordered under `-j`; SQL quoting of
paths; the success rule stated on the sign-model IC; polars >= 1.21.

### 8.12 Results summary

`make report` writes `results/SUMMARY.md` (development days, labelled as such) and,
after the holdout run, `results/HOLDOUT_SUMMARY.md`: sign-model, ridge and OLS IC
tables with intervals, the strategy search with gross / net / 2x-cost P&L, the DSR,
the bounce check, volatility terciles and measured spreads. `site/index.qmd`
includes it, so the page and the numbers cannot drift apart.

### 8.13 Reproducibility

- `uv.lock` pins every dependency; `.python-version` = 3.12.
- `make all` = data → features → eval → report; CI runs lint and tests on every push.
- Seeds for the bootstrap come from `configs/study.toml`.
