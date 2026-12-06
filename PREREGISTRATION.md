# Pre-registration: crypto signal research study

> **Status: frozen.** This plan and `configs/study.toml` were frozen at commit `a70eb34`
> (tag `prereg-v1`), pushed to `main` on 2026-12-06 before any holdout day was
> downloaded. The code refuses holdout data unless that tag exists, `CSR_OPEN_HOLDOUT=1`
> is set and the `[window]` section is unchanged ([`src/csr/config.py`](src/csr/config.py)).
> The holdout was then run once; results are in [`docs/report.md`](docs/report.md).
> Changes since the freeze are listed in section 10. Implementation details:
> [`docs/methodology.md`](docs/methodology.md).

## 1. Question

Do order-flow imbalance, the futures-spot basis, or reversal after large trades
predict BTCUSDT and ETHUSDT returns over 1 second to 5 minutes, out of sample and
after trading costs?

## 2. Data

* Binance Vision public data: spot and USD-M futures `aggTrades`, plus 1-minute klines.
* Symbols: BTCUSDT, ETHUSDT. Markets: spot, USD-M futures.
* Window: 60 consecutive UTC days, **2026-10-07 to 2026-12-05** (`configs/study.toml`).

| Segment     | Days   | Dates                   | Use                                                    |
|-------------|--------|-------------------------|--------------------------------------------------------|
| Development | 1–40   | 2026-10-07 – 2026-11-15 | build features, walk-forward tests, choose settings     |
| Holdout     | 41–60  | 2026-11-16 – 2026-12-05 | opened once, after this plan is frozen; never tuned on  |

* Every file is verified against its published SHA-256 `.CHECKSUM`; `make data` fails if any is missing.
* Timestamps normalized to UTC nanoseconds (spot files are microseconds, futures milliseconds).
* Trade sign: `is_buyer_maker = true` means the seller was the aggressor, sign −1.
* Outages: a bar is *stale* after more than 60 s without a trade. Labels whose window
  touches a stale bar are excluded, and no position is opened on a stale bar.

## 3. Bars and labels

* 1-second bars per market: last price, VWAP, buy volume, sell volume, trade count.
  A bar stamped `t` covers `[t, t+1s)`; decisions on row `t` are made at `t+1s`.
* **Primary label:** forward log return of the last price, `log p(t+h) − log p(t)`,
  for h = 1, 5, 30, 60, 300 seconds, separately for spot and futures.
* **Robustness label:** the same return with entry one bar later,
  `log p(t+1+h) − log p(t+1)`, to check that no result is bid-ask bounce.

## 4. Hypotheses (signs frozen)

| ID | Feature | Definition | Expected sign | Markets | Horizons |
|----|---------|------------|---------------|---------|----------|
| H1 | Flow imbalance | `(buy vol − sell vol) / total vol` over 1, 5, 30, 60 s | **positive** (continuation) | spot, futures | 1–300 s |
| H2 | Basis | `log(fut) − log(spot)`, z-scored over a rolling 3600 s (min 600 s) | **negative** | **futures** | 1–300 s |
| H3 | Large-trade reversal | trades ≥ 99.9th percentile of size on the previous UTC day, signed by side, decayed with τ = 60 s | **negative** (reversal) | spot, futures | 1–300 s |
| H4 | Basis, spot leg | as H2 | **positive** (futures lead spot) | **spot** | 1–300 s |

H4 was added after exploring development days (see section 11); H1–H3 were declared
before any development result was computed.

## 5. Method

1. **Splits.** Walk forward by day over development days: train on all earlier days
   (first test day after 5 training days, so 35 test days), test on the next. Purge any
   training row whose label window `[t, t+h+1s]` comes within 300 s (the longest
   horizon) of the test day on either side; drop test rows whose label leaves the day.
2. **Models.** Each feature alone with its registered sign (no fitting), then ridge
   regression (α = 1, standardized on training rows) on all six features.
3. **Prediction metrics.** Daily Spearman IC, hit rate, Newey-West t-statistic
   (5 lags) of the daily IC series.
4. **Strategy.** Hold the sign of the ridge prediction for one horizon when
   |prediction| exceeds a threshold; P&L net of fees and half spread on entry and exit;
   gross versus net P&L and turnover reported.
5. **Search correction.** Every variant tried is logged to `results/runs.csv`; the best
   one's daily Sharpe is deflated (Bailey and López de Prado, 2014).
6. **Robustness.** By day, by day-volatility tercile, BTC vs ETH, spot vs futures, entry
   delayed one bar, costs doubled.
7. **Holdout.** Run once: the IC grid of section 5.2 with models trained walk forward on
   all earlier days (development included), and the best development strategy variant
   with its settings unchanged. Reported whatever it shows.

## 6. Primary metric and success rule

* **Primary metric:** mean daily Spearman IC on the 20 holdout days, with a
  block-bootstrap 95% interval that resamples days (10,000 replications, block of 1 day,
  seed 20261206).
* **Success:** the interval excludes zero **with the registered sign** (for ridge,
  positive). A hypothesis succeeds at a horizon only on this rule; an interval
  excluding zero with the wrong sign is a failure of the hypothesis.
* The full grid (hypotheses × horizons × markets × symbols) is reported. With this
  many cells some will pass by chance, so a feature is called **supported** only if
  it passes at two or more horizons in at least three of the four symbol × market
  cells (for H2 and H4, which cover two cells: in both). H1 is supported if at least
  two of its four flow windows are. The verdicts are computed by `src/csr/report.py`.
* **Economic success** (secondary): positive net P&L of the frozen best variant on the
  holdout, and a development deflated Sharpe ratio above 0.95.

## 7. Strategy grid and variant budget

At most **60** distinct variants, counted in `results/runs.csv` (the code refuses the
61st). The grid uses the whole budget, declared before the search is run:

* model: ridge on all features
* horizon (= holding period): 1, 5, 30, 60, 300 s
* entry threshold: the 90th, 99th or 99.9th percentile of |prediction| over all
  **earlier** out-of-sample days (the first test day is not traded)
* market × symbol: spot / futures × BTCUSDT / ETHUSDT

5 × 3 × 2 × 2 = 60. The best variant is the one with the highest net daily Sharpe on
development days. The univariate and ridge IC grid of section 5 is the fixed primary
analysis and does not count against the budget.

## 8. Cost model

One-way cost per fill = taker fee + half spread, as a fraction of traded notional,
paid on entry and on exit.

| Market | Taker fee (regular tier, no BNB discount) | Source, accessed 2026-12-06 |
|---|---|---|
| Spot | 0.100% | Binance fee schedule, <https://www.binance.com/en/fee/schedule> |
| USD-M futures | 0.050% | Binance futures fee FAQ, <https://www.binance.com/en/support/faq/360033544231> |

Half spread: median over the 40 development days of the daily bounce estimate
(consecutive opposite-side aggTrades under 100 ms apart; `src/csr/costs.py`), with the
Roll (1984) estimator as a cross-check. Measured values (`results/half_spreads.csv`):

| | BTCUSDT | ETHUSDT |
|---|---:|---:|
| Spot | 0.0006 bp | 0.0213 bp |
| USD-M futures | 0.0062 bp | 0.0214 bp |

The quoted spread is about one tick, so the fee dominates. All strategy results are
repeated with costs doubled. Maker execution and fee discounts are out of scope: the
study tests whether the signals pay a liquidity taker.

## 9. Negative results

If no hypothesis meets the success rule on the holdout, or no strategy survives
costs, the study is a **negative result** and is published with the same prominence
as a positive one, with all tables.

## 10. Deviations

Any change after the `prereg-v1` tag is listed here with date and reason.

* **2026-12-06, success-rule implementation corrected (found after the holdout run).**
  A `sign:` model predicts *registered sign x feature*, so its IC is already oriented:
  positive means the feature moves returns in the registered direction. The function
  that applied section 6 (`report.verdict`) multiplied by the registered sign a second
  time, which reversed the verdict for the two negative-sign hypotheses, H2 and H3, on
  both development and holdout days. H1, H4, ridge and every strategy number were
  unaffected (sign +1, or no sign involved). The rule in section 6 is unchanged; the code
  now implements it as written, with tests that run a feature with a known direction
  through a sign model to a verdict (`tests/test_report.py`). Raw-feature ICs computed
  directly from the feature tables confirm the corrected direction. For the record, the
  uncorrected code reported H2 *supported* and H3 *not supported* on the holdout; under the
  registered rule H2 is **not supported** (wrong sign) and H3 is **supported**. No model,
  feature, threshold or data choice was changed.
* **2026-12-06, descriptive analyses added after the holdout run** (lead-lag, break-even
  cost, daily activity; `src/csr/analysis.py`). They are labelled as complementary in
  the report and enter no verdict.

## 11. Amendments before freezing

Changes made after development-day results were seen, before the tag. Development
days exist to choose settings; the holdout remains untouched and is the only
confirmatory test.

* **2026-12-06, H4 added.** On development days the basis z-score had a mean daily IC
  of about +0.2 with 5-second **spot** returns (still about +0.15 with entry delayed one
  bar), i.e. futures lead spot. H2 as declared covers futures only, so the spot leg is
  registered as its own hypothesis with the sign seen on development days. Its
  development-day result is therefore not evidence; only the holdout is.
