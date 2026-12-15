# Pre-registration, phase 2: execution-aware strategies on the phase-1 signals

> **Status: declared before the simulator was run on any data.** Frozen with
> `configs/phase2.toml` at git tag `prereg-v2`. Phase 1 (hypothesis tests) is
> [`PREREGISTRATION.md`](PREREGISTRATION.md); its results are in
> [`docs/report.md`](docs/report.md).

## 1. Motivation

Phase 1 found second-scale predictability that replicates out of sample but does not
pay a liquidity taker. The gross edge of the best variants is 1–4 bp per round trip,
against 10 bp of taker cost on futures. The frozen best variant lost 46 bp a day on the
holdout. The forecasts themselves are small: the strongest 0.1% of 300-second ridge
predictions on BTC futures expect about 3 bp. A better model alone cannot close a gap
that size. Phase 2 therefore keeps the phase-1 signals unchanged and changes how they
are traded:

1. **Execution.** Futures maker fees are 2 bp against 5 bp for takers. Entering, or
   entering and exiting, with passive orders could cut the round-trip cost from 10 bp to
   4–7 bp. The price is adverse selection and missed fills, which the simulator models
   from trades.
2. **Exits.** A fixed hold pays the round trip every horizon. A signal-based exit keeps
   a position while the forecast still supports it, so each round trip earns more.
3. **Activity.** Phase-1 ICs fell on the busiest days. A "calm" filter skips entries
   when recent trading is heavier than usual.

The question: **is there a strategy in this family that is demonstrably better than the
phase-1 frozen variant, net of costs, on days it was not selected on?**

## 2. Data and signals

* Signals: the phase-1 walk-forward ridge predictions (all six features) for the 60 s and
  300 s labels. Development days: the 35 walk-forward test days. Holdout days: models
  trained on all earlier days. No model is refitted or re-specified.
* Markets: BTCUSDT and ETHUSDT USD-M perpetual futures. Spot is excluded: its maker and
  taker fees are both 0.10%, so a round trip costs 20 bp.
* Quotes are inferred from trades, per second: the bid proxy is the last seller-initiated
  price and the ask proxy the last buyer-initiated price; the simulator also uses the
  lowest seller-initiated and highest buyer-initiated price in each second.

## 3. Strategy family

A decision on bar `t` uses only the prediction and quotes known at the end of bar `t`.
One position at a time per symbol, sized at one unit of notional, closed by the end of
each UTC day.

* **Entry signal:** `|prediction| >` the q-quantile of |prediction| over all earlier
  out-of-sample days (as in phase 1); side = sign of the prediction; no entry on a stale
  bar.
* **Execution**
  * `taker`: enter and exit at the bar's last price, paying the taker fee plus the measured
    half spread (exactly the phase-1 rule).
  * `maker_entry`: post a limit order at the bid proxy (long) or ask proxy (short) at the
    end of bar `t`. It fills at that price in the first of the next 10 bars in which the
    market trades strictly through it (a seller-initiated trade below a resting bid, a
    buyer-initiated trade above a resting ask). Otherwise it is cancelled at no cost. Exit
    as `taker`.
  * `maker_both`: maker entry as above. The exit is a passive order at the opposite proxy
    under the same trade-through rule; if it has not filled after 10 bars, the position
    is closed at the last price with a taker fill.
  * Maker fills pay the maker fee and no half spread; taker fills pay the taker fee plus
    the half spread.
* **Exit**
  * `fixed`: exit `horizon` bars after the entry fill.
  * `signal`: hold at least `horizon` bars, then exit on the first bar where
    side × prediction ≤ 0, and at the latest after 5 × `horizon` bars.
* **Filter**
  * `none`.
  * `calm`: enter only when the number of trades in the last 300 s is at most the previous
    UTC day's median of that rolling count.

Grid: 2 symbols × 2 signal horizons (60, 300 s) × 3 quantiles (0.99, 0.999, 0.9999) × 3
executions × 2 exits × 2 filters = **144 variants, the whole budget** (the 145th is
refused). The phase-1 frozen variant (BTC, 300 s, q = 0.999, taker, fixed, none) is one
of the 144 and is the **baseline**. In taker mode the simulator must reproduce the
phase-1 strategy results exactly; this is tested.

## 4. Costs

Binance USD-M futures, regular tier (VIP 0), accessed 2026-12-06
(<https://www.binance.com/en/support/faq/360033544231>): maker 0.020%, taker 0.050%.
The half spread is the phase-1 measurement. Sensitivities: fees paid in BNB (10% off),
all costs doubled, the "touch" fill rule (a passive order fills when the market trades at
its price, not only through it), and a fee frontier: the maker and taker fee pairs at
which each strategy breaks even.

## 5. Selection (development days only)

The selected strategy is the variant with the **highest daily net Sharpe at VIP 0 fees
on development days**, among variants with at least 30 trades there. Its development
Sharpe is deflated for N = 144 trials, and also for N = 204 (phase 1's 60 plus these).
The selection code reads development rows only.

## 6. Evaluation and success rule

**Primary test, holdout days (20).** The holdout was opened once in phase 1 to test the
signals. No phase-2 choice is made on it: the grid is declared here, and selection reads
development days only. The design was, however, informed by phase-1 holdout results
(execution as the bottleneck, weaker ICs on busy days), so the forward window below is
the clean confirmation.

* `d_t` = net daily P&L of the selected strategy − net daily P&L of the baseline, on each
  holdout day, at VIP 0 fees.
* **Demonstrably better:** the 95% interval of mean `d_t` (day bootstrap, 10,000
  replications, seed 20261207) lies above zero, **and** the selected strategy's
  break-even one-way cost covers a larger share of its actual cost than the baseline's.
  The second condition stops a strategy from winning merely by trading less.
* **Profitable** (stronger, reported separately): the selected strategy's mean daily net
  P&L on the holdout is above zero.

**Confirmatory test, forward window.** The 30 days from 2026-12-06 are scored once with
the selected strategy and the baseline, under the same rule. The plan was written on
2026-12-06, before any of these days was published. Some had been published by the time
it was frozen at `prereg-v2`, but none was read for this study. The data loader refuses
every day from 2026-12-06 on until tag `prereg-v2` exists and `CSR_OPEN_FORWARD=1` is
set, and the forward run is the only step that sets it. The
window is clean because no phase-2 choice can see it, not because it was unpublished.

All 144 variants are reported, on development and holdout days.

## 7. Negative results

If no variant beats the baseline under the rule, or none is profitable, that is reported
with the same prominence, with every table.

## 8. Implementation details (settled before the tag)

The simulator (`src/csr/execution.py`, `src/csr/phase2.py`) was written and tested on
synthetic data only before `prereg-v2`. It settles these points that §2–§6 leave open:

1. **Data guard.** Every phase-2 step refuses real data until tag `prereg-v2` exists, so
   the plan is frozen before the simulator sees any day, development days included. The
   check sits in each phase-2 function, not only in the `make` targets. Forward days are
   locked from 2026-12-06 (or the config's start, if earlier): editing the config cannot
   unlock one.
2. **One order or position at a time.** After a passive entry order expires unfilled
   (end of bar `t + 10`), the next entry can be decided on bar `t + 10`. After a position
   closes on bar `x`, the next entry can be decided on bar `x` (as in phase 1).
3. **End of day.** A day's bars are its scored prediction rows, the clock phase 1 trades
   on. Rows whose label would run past midnight are not scored, so a day ends h + 1
   seconds early (23:54:59 for h = 300), the same for every variant. Taker and passive
   variants therefore share one clock, and the taker / fixed / none variant stays phase 1.
   A passive order (entry or `maker_both` exit) can fill up to the day's second-to-last
   bar, so no position is opened and closed on the last bar. Every exit is moved to the
   last bar at the latest and filled there as a taker; for `maker_both` that close counts
   as a taker exit.
4. **Signal exit.** A missing prediction (the ridge has no complete feature row) does not
   end the hold; the cap of 5 × horizon still applies. An entry signal on the day's last
   bar opens nothing under a signal exit.
5. **`maker_both` exit with no opposite proxy** (no buyer- or seller-initiated trade yet
   since the start of the build, which reads two days before the segment's first day; the
   proxies carry across midnight): the position is closed with a taker fill on the decision bar.
6. **Taker variants** are priced by the phase-1 accounting itself: two same-side holds
   that meet form one continuous position with no trade between them, and trades are
   counted as phase 1 counts them. The taker / fixed / none variant therefore reproduces
   phase 1 bit for bit, day by day (`tests/test_execution.py`, `tests/test_phase2.py`).
7. **Calm filter.** The rolling count is the trades in bars `t - 299 .. t`. The first day
   of a build has no previous-day median and never counts as calm; the build reads two
   earlier days first, so the first holdout (forward) day's limit comes from the last
   development (holdout) day.
8. **Sensitivities.** "Fees in BNB" and "all costs doubled" re-price the same fills.
   The "touch" rule re-simulates the passive variants (fills change) and is reported as
   `net_alt_fill`. The fee frontier is the line `maker x maker notional + (taker + half
   spread) x taker notional = gross P&L`, reported per variant with the taker fee at which
   it breaks even at the VIP 0 maker fee, and the maker fee at which it breaks even at the
   VIP 0 taker fee.
9. **Break-even cover** = gross P&L / cost at VIP 0 fees, which equals the break-even
   one-way cost divided by the actual one-way cost per unit traded. The success rule
   compares it for the selected variant and the baseline on the days being tested.
10. **Deflation for N = 204.** N counts every phase-1 variant in `results/runs.csv` plus
    the 144; the variance is taken over the finite development net Sharpes of both phases.
11. **Paired test.** The bootstrap resamples days independently (seed 20261207). A day
    on which a variant has no row (no threshold yet; not expected on the holdout or the
    forward window) counts as zero P&L for it.
12. **Selection is final.** Before the holdout or forward step reads, builds or evaluates
    anything for its days, it checks that `selection.json` holds the development winner of
    the logged grid and the registered baseline, then writes `selection.lock`. Once the lock or any holdout or
    forward output exists, the development search refuses to run. A retry after a failed
    step must carry the locked selection. The holdout and forward tests each run once. A
    closed step refuses before it rebuilds any input, prediction or feature.
13. **Undefined Sharpe.** A variant whose development net Sharpe is undefined (constant
    daily P&L) cannot be selected; if no eligible variant has a finite Sharpe, selection
    stops with an error. An exact tie goes to the smallest variant key. `dev_variants.csv`
    keeps every value exactly, so the holdout and forward check recomputes the same winner.
14. **Tag check.** If `prereg-v2` exists but `configs/phase2.toml` cannot be read at it,
    phase 2 refuses to run. Phase 2 trades phase 1's predictions unchanged, so every
    phase-2 step also checks the study config it runs on (whichever file it was loaded
    from) against `configs/study.toml` at `prereg-v1`, which must be readable: a change to a
    section that makes those predictions (`window`, `data`, `labels`, `features`, `cv`,
    `models`) refuses, and any other changed section is logged as a deviation.

## 9. Deviations

Any change after the `prereg-v2` tag is listed here with date and reason.

* (none yet)
