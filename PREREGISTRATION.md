# Pre-registration: crypto signal research study

> **Status: DRAFT.** Not frozen. Re-verify the fees (section 8) on the day, commit, then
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
* Outages: a bar with no trade for more than 60 s is *stale*; any label whose window
  touches a stale bar, and `basis_z` on stale bars, are excluded. Development data
  has one such outage: USD-M futures, 2026-10-27 00:02:46-00:30:05 UTC (both symbols).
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
| H2 | Basis | `log(fut) - log(spot)`, z-scored over a rolling 3600 s (min 600 s) | **negative** on futures returns (tested on futures only) | 1-300 s |
| H3 | Large-trade reversal | trades >= 99.9th percentile of size on the previous UTC day, signed by side, decayed with tau = 60 s | **negative** (reversal) | 1-300 s |

## 5. Method

1. **Splits.** Walk forward by day over development days: train on all earlier
   days (first test day after 5 training days), test on the next. Purge any
   training row whose label window `[t, t+h+1s]` comes within 300 s (the
   longest horizon) of the test day on either side.
2. **Models.** Each feature alone: the pre-registered sign (`sign:<f>`, the primary
   test of H1-H3) and a one-variable OLS fit walk forward (`ols:<f>`, exploratory);
   then ridge regression (alpha = 1, standardized on training rows) on all features.
3. **Prediction metrics.** Daily Spearman IC, hit rate, Newey-West t-statistic
   (5 lags) of the daily IC series.
4. **Strategy.** Hold the sign of the prediction for one horizon when |prediction|
   passes a threshold; P&L net of fees and half spread; report turnover and gross
   versus net P&L. The threshold on test day k is a quantile (0.99 or 0.999) of
   |prediction| over the out-of-sample predictions of earlier test days only. Grid:
   ridge x 5 horizons x 2 quantiles x 2 markets x 2 symbols = 40 variants.
5. **Search correction.** Every variant tried is logged to `results/runs.csv`;
   the best one's Sharpe is deflated (Bailey and López de Prado, 2014).
6. **Robustness.** By day, by volatility tercile, BTC vs ETH, spot vs futures, costs
   doubled, and a bid-ask-bounce check: IC of the sign models on a skip-one-bar label
   `log p(t+1+h) - log p(t+1)`, which starts after the trade that set the feature.
7. **Holdout.** Run once with the frozen best settings; reported whatever it shows.

## 6. Primary metric and success rule

* **Primary metric:** mean daily Spearman IC on the 20 holdout days, with a
  block-bootstrap 95% interval that resamples days (10,000 replications, block of 1 day,
  seed 20261206).
* **Which IC:** the IC of the pre-registered sign model, i.e. Spearman correlation
  between `expected sign x feature` and the forward return (models `sign:<f>`). For
  every hypothesis the expected direction is therefore a **positive** reported IC;
  for H2 and H3 this is a negative correlation of the raw feature with returns.
* **Success:** the interval of that IC lies entirely above zero. A hypothesis
  succeeds at a horizon only on this rule; an interval entirely below zero (the
  opposite sign) is reported as a failure of the hypothesis, not as a discovery.
* **Economic success** (secondary): positive net P&L on the holdout after the
  cost model below, and a deflated Sharpe ratio above 0.95.

## 7. Variant budget

At most **60** distinct feature x horizon x threshold x market x symbol
combinations will be tried in the strategy search on development days, counted
in `results/runs.csv` (the code refuses the 61st). The univariate and ridge IC
grid in section 5 is the fixed primary analysis and is reported in full.

## 8. Cost model

* Taker fee, regular (base) tier, as found on 2026-12-06 (**re-verify on the
  Binance fee page on the day of freezing and update the date**):
  * Spot: **0.10%** (Binance spot fee schedule, regular tier; corroborated by
    cryptopotato.com/binance-fees, accessed 2026-12-06)
  * USD-M futures: **0.05%** (binance.com/support/faq/360033544231, "Binance Futures
    Fee Structure & Fee Calculations", accessed 2026-12-06)
  * No BNB discount and no promotions are assumed.
* Plus half the typical spread per market and symbol, measured on development days
  only with the "bounce" estimator (`src/csr/costs.py`): for consecutive aggTrades of
  opposite side less than 100 ms apart, `p_buy - p_sell` estimates the quoted spread;
  the half spread is the median over all such pairs of each day, then the median over
  days. Values: `results/half_spread.csv`, copied into `configs/study.toml`:

  | Market / symbol | Half spread (bps) | One tick, as a half spread (bps) |
  |---|---|---|
  | spot BTCUSDT | 0.00062 | 0.005 / ~77,000 = 0.00065 |
  | futures BTCUSDT | 0.0062 | 0.05 / ~77,000 = 0.0065 |
  | spot ETHUSDT | 0.0213 | 0.005 / ~2,300 = 0.0217 |
  | futures ETHUSDT | 0.0214 | 0.005 / ~2,300 = 0.0217 |

  The spread is one tick, so the round-trip cost is essentially two taker fees:
  about 20 bps on spot and 10 bps on futures. The Roll estimator is undefined on
  spot (positive autocovariance of price changes) and is not used.
* Robustness: all results repeated with costs doubled.

## 9. Negative results

If no hypothesis meets the success rule on the holdout, or no strategy survives
costs, the study is a **negative result** and will be published on the
portfolio page with the same prominence as a positive one, with all tables.

## 10. Deviations

Any change after the `prereg-v1` tag is listed here with date and reason.

* (none yet)
