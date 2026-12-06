# Pre-registration: crypto signal research study

> **Status: DRAFT.** Not frozen. Finish the items marked **TODO**, commit, then
> `git tag prereg-v1 && git push origin prereg-v1` (session 5) **before** any
> holdout day is read. The code refuses holdout data until that tag exists and
> `CSR_OPEN_HOLDOUT=1` is set (`src/csr/config.py`).

## 1. Question

Do order-flow imbalance, the futures-spot basis, or reversal after large trades
predict BTCUSDT and ETHUSDT returns over 1 second to 5 minutes, out of sample and
after trading costs?

## 2. Data

* Binance Vision public data: spot and USD-M futures `aggTrades`, plus 1-minute klines.
* Symbols: BTCUSDT, ETHUSDT. Markets: spot, USD-M futures.
* Window: 60 consecutive UTC days, **2026-10-07 to 2026-12-05** (`configs/study.toml`).

| Segment     | Days   | Dates                   | Use                                              |
|-------------|--------|-------------------------|--------------------------------------------------|
| Development | 1-40   | 2026-10-07 - 2026-11-15 | build features, walk-forward tests, choose settings |
| Holdout     | 41-60  | 2026-11-16 - 2026-12-05 | opened once, after this plan is frozen; never tuned on |

* Every file is verified against its published SHA-256 `.CHECKSUM`.
* Timestamps normalized to UTC nanoseconds (spot files are microseconds, futures milliseconds).
* Trade sign: `is_buyer_maker = true` means the seller was the aggressor, sign -1.

## 3. Bars and labels

* 1-second bars per market: last price, VWAP, buy volume, sell volume, trade count.
  A bar stamped `t` covers `[t, t+1s)`; decisions on row `t` are made at `t+1s`.
* Labels: forward log return of the last price, `log p(t+h) - log p(t)`, for
  h = 1, 5, 30, 60, 300 seconds, separately for spot and futures.

## 4. Hypotheses (signs frozen)

| ID | Feature | Definition | Expected sign | Horizons |
|----|---------|------------|---------------|----------|
| H1 | Flow imbalance | `(buy vol - sell vol) / total vol` over 1, 5, 30, 60 s | **positive** (continuation) | 1-300 s |
| H2 | Basis | `log(fut) - log(spot)`, z-scored over a rolling 3600 s (min 600 s) | **negative** on futures returns | 1-300 s |
| H3 | Large-trade reversal | trades >= 99.9th percentile of size on the previous UTC day, signed by side, decayed with tau = 60 s | **negative** (reversal) | 1-300 s |

## 5. Method

1. **Splits.** Walk forward by day over development days: train on all earlier
   days (first test day after 5 training days), test on the next. Purge any
   training row whose label window `[t, t+h+1s]` comes within 300 s (the
   longest horizon) of the test day on either side.
2. **Models.** Each feature alone (pre-registered sign; one-variable OLS), then
   ridge regression (alpha = 1, standardized on training rows) on all features.
3. **Prediction metrics.** Daily Spearman IC, hit rate, Newey-West t-statistic
   (5 lags) of the daily IC series.
4. **Strategy.** Hold the sign of the prediction for one horizon when |prediction|
   passes a threshold; P&L net of fees and half spread; report turnover and gross
   versus net P&L.
5. **Search correction.** Every variant tried is logged to `results/runs.csv`;
   the best one's Sharpe is deflated (Bailey and López de Prado, 2014).
6. **Robustness.** By day, by volatility tercile, BTC vs ETH, spot vs futures, costs doubled.
7. **Holdout.** Run once with the frozen best settings; reported whatever it shows.

## 6. Primary metric and success rule

* **Primary metric:** mean daily Spearman IC on the 20 holdout days, with a
  block-bootstrap 95% interval that resamples days (10,000 replications, block of 1 day,
  seed 20261206).
* **Success:** the interval excludes zero **with the expected sign**. A hypothesis
  succeeds at a horizon only on this rule; an interval excluding zero with the
  wrong sign is reported as a failure of the hypothesis.
* **Economic success** (secondary): positive net P&L on the holdout after the
  cost model below, and a deflated Sharpe ratio above 0.95.

## 7. Variant budget

At most **60** distinct feature x horizon x threshold x market x symbol
combinations will be tried in the strategy search on development days, counted
in `results/runs.csv` (the code refuses the 61st). The univariate and ridge IC
grid in section 5 is the fixed primary analysis and is reported in full.

## 8. Cost model

* **TODO (session 5):** look up the current Binance taker fees for the base tier
  on the day of freezing and cite page and date here:
  * Spot taker fee: ____ (source: ____, accessed ____)
  * USD-M futures taker fee: ____ (source: ____, accessed ____)
* Plus half the typical spread per market and symbol, measured on development
  days only (method: **TODO** e.g. median half of the 1-second high-low of
  aggTrade prices at the touch, or from quote data if available).
* Robustness: all results repeated with costs doubled.

## 9. Negative results

If no hypothesis meets the success rule on the holdout, or no strategy survives
costs, the study is a **negative result** and will be published on the
portfolio page with the same prominence as a positive one, with all tables.

## 10. Deviations

Any change after the `prereg-v1` tag is listed here with date and reason.

* (none yet)
