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

**Confirmatory test, forward window.** The 30 days from 2026-12-06, not yet published
when this plan was frozen, are scored once with the selected strategy and the baseline,
under the same rule. The simulator refuses forward days until tag `prereg-v2` exists and
`CSR_OPEN_FORWARD=1` is set.

All 144 variants are reported, on development and holdout days.

## 7. Negative results

If no variant beats the baseline under the rule, or none is profitable, that is reported
with the same prominence, with every table.

## 8. Deviations

Any change after the `prereg-v2` tag is listed here with date and reason.

* (none yet)
