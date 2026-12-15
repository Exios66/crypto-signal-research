# Playground: toxicity of passive fills

Contains data from Binance Vision; the tables and charts here are licensed CC BY-NC-SA 4.0.

**Exploratory, not confirmatory.** This study uses the 30 days *before* the study
window (2026-09-06 to 2026-10-05; the first is warm-up, so 29 days are scored). It
reads none of the development, holdout or forward days, and it does not run the
phase-2 simulator. Phase 2 is frozen and nothing here changes it. A finding here is a
hypothesis for a future pre-registered phase, to be tested on fresh days.

Reproduce: `make playground-toxicity` (downloads about 0.9 GB of zips, then a few minutes).
Code: `src/csr/playground/toxicity.py`; tests: `tests/test_toxicity.py`.

## Question

Phase 2 enters, and sometimes exits, with passive orders. A passive order is filled
most readily when the market is about to move through it. How large is that adverse
selection on USD-M BTC and ETH perpetuals, and can it be predicted from what is known
before the fill?

## Set-up

- **Fills.** These use the phase-2 trade-through rule on the same trade-based quote
  proxies (`csr.quotes`). A buy posted at the end of second k−1 at the bid proxy fills
  in second k if a sell prints strictly below it; a sell mirrors this. Every second
  posts on both sides; there is no inventory and no queue model.
  BTC: 613,347 fills (21,150 a day). ETH: 852,077 fills (29,382 a day).
- **Markout.** The maker-side return in bp from the fill price to the last price h
  seconds later, for h = 0, 5, 30, 60 and 300 s. It is null across any stale bar.
  Adverse = −markout.
- **Indicators.** Twelve, all known at the end of second k−1 (listed in the module
  docstring). Directional ones are oriented so that a high value means pressure
  against the order.
- **Evaluation.**
  - Daily Spearman IC with a day-bootstrap 95% interval.
  - Markout means by within-day decile.
  - A walk-forward ridge score: refit before each day on fills whose markout ended
    before that day began, 5 training days minimum, so 24 test days.
  - A skip rule at the 50/80/90% quantile of the training days' fitted scores.

## Results

### 1. Every passive fill starts behind, and most of it happens at once

| | 0 s | 5 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|---|
| BTC mean markout (bp) | −0.69 | −0.93 | −0.98 | −0.98 | −0.95 |
| ETH mean markout (bp) | −0.76 | −0.96 | −0.99 | −0.98 | −0.97 |
| BTC share of fills losing | 92% | 78% | 63% | 59% | 54% |

(`markout_profile.csv`)

About 70% (BTC) to 77% (ETH) of the roughly 1 bp adverse move has already happened
in the fill second,
and the move is complete by 30 s. After that the mean is flat. The 300 s markout
differs by side: sells −1.23 bp, buys −0.66 bp, which is the month's drift. The fill
rule makes this partly mechanical: a buy fills only when price trades through it.

**What it means for phase 2.**
- Conditional on a fill, about 1 bp of adverse selection is a third of the 3 bp fee
  gap between taker (5 bp) and maker (2 bp).
- The phase-2 simulator uses the same proxies and fill rule, so this cost is already
  inside phase 2's maker P&L. It is not an extra cost on top.
- What this study does **not** measure is the other side of passive execution: the
  orders that are not filled, because the market moved away from them.

### 2. Which indicators flag toxic fills

![IC forest](figures/ic_forest.png)

(`indicator_ic.csv`, `decile_markouts.csv`)

**Short horizons (5 s): direction and volatility.**
- Fills that follow flow or price moving *against* the order are **less** adverse.
  - flow_5s: IC −0.060 BTC, −0.043 ETH.
  - ret_10s: −0.046 BTC, −0.041 ETH.
  - Mean markout, top vs bottom flow_5s decile: −0.80 vs −1.05 bp on BTC.
  - That is short-term reversal, the same effect phase 1 studied, seen from the
    maker's side.
- Fills in volatile, wide-proxy moments are **more** adverse.
  - rv_60s: IC +0.035 BTC, +0.025 ETH.
  - spread_ticks: +0.023 on both.
- VPIN carries a little at 5 s (+0.011, +0.010) and nothing from 30 s on.
- Trade intensity and large-trade counts carry nothing useful.

**Longer horizons (60–300 s).**
- Book-depth imbalance within ±1% is the one indicator that **grows** with horizon,
  where more depth on the far side means more adverse. depth_imb_1 at 300 s: IC
  +0.039 BTC [0.008, 0.070], +0.050 ETH [0.028, 0.073].
- Flow and return indicators keep a negative rank IC, about −0.02 to −0.04.

**Caveat on ranks vs means.** At 300 s a markout's standard deviation is 12–23 bp
against a mean of about 1 bp. Rank IC follows the median, and P&L follows the mean,
and in the extreme deciles they part.
- BTC ret_60s, top decile: the median is the best of any decile (−0.25 bp), but the
  mean is the worst (−1.37 bp). Most fills after a sharp move against the order
  recover, and a few are run over hard.
- depth_imb_1 agrees on both (BTC median +0.10 → −1.73 bp from decile 1 to 10).
- Treat the long-horizon rank ICs as statements about the typical fill, not the
  average one.

### 3. A combined toxicity score works only at 5 s, and is worth little there

![calibration](figures/calibration.png)
![skip rule](figures/skip_gain.png)

(`score_ic.csv`, `score_calibration.csv`, `skip_rule.csv`; model `ridge_winsor`)

| test-day IC (24 days) | 5 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|
| BTC | +0.078 [0.065, 0.093] | +0.004 | −0.003 | −0.038 [−0.058, −0.017] |
| ETH | +0.059 [0.049, 0.070] | +0.012 [0.004, 0.021] | +0.019 [0.007, 0.030] | +0.003 |

**At 5 s** the score is well calibrated: its deciles sit on the diagonal. Skipping
the top half of fills by score keeps fills about 0.04 bp per posted fill better than
skipping half at random. BTC: 0.043 [0.038, 0.047]; ETH: 0.040 [0.035, 0.044]. All
24 days are positive for both. It is real, but it is about 4% of the 1 bp adverse
cost, so not worth an extra rule.

**Beyond 5 s** the score fails out of sample.
- For BTC at 300 s it inverts: the top-score decile has the least adverse markout.
- Part of this is day drift. Removing each day's mean markout per side moves the BTC
  300 s IC from −0.038 to −0.014 (a one-off check, not in the tables).
- The rest is the rank-versus-mean tail problem above: a least-squares fit chases the
  tails.

## What went wrong along the way (kept, not hidden)

- **The skip rule's first measure was misleading.** Every fill loses about 3 bp net of
  the maker fee, so skipping *any* half of fills "gained" about 1.4 bp per fill. A
  random half did as well. The selection gain over a random skip is now the reported
  measure, and a test checks that it is zero for a random score.
- **The raw ridge score failed.** Its in-sample IC was 0.007, and at 300 s it gave
  ret_60s the wrong sign, because fat tails drove the fit: markouts of ±100 bp at the
  0.1/99.9 percentiles, spreads up to 1,060 ticks. A winsorized variant clips at the
  training days' 0.5/99.5 percentiles. Both are reported (`model` column) and both are
  counted.
- **Flow residual bug.** Rolling float sums left a residual after an empty window, so
  flow came out near ±4 after quiet spells. It is fixed (an integer trade count
  decides emptiness), and there is a regression test. The ICs barely moved.
- **NaN markouts.** Markouts across stale bars were NaN, which made two decile means
  NaN. They are now stored as null.
- **Found in review (2026-12-15), fixed and re-run.** None changed a conclusion; every
  number here is from the re-run.
  - `large_30s` used the *current* day's 99.9% trade size, not the previous day's as
    documented, so a later trade could change earlier values: a look-ahead. Its ICs moved
    by at most 0.003.
  - A fill late in the day could enter training although its markout read the test
    day's prices. Training now uses only markouts that ended before the test day.
  - A missing book-depth file would have carried the previous day's last snapshot all
    day; snapshots now expire after 2 minutes. No file was missing in this run.
  - VPIN put the warm-up day's flow into the first volume bucket, so it leaked into the
    first scored day. Flow before a bucket size exists is now ignored; VPIN ICs moved by
    at most 0.0015 (ETH 5 s: +0.012 to +0.010).
  - A test fill with no score (a feature it needs is missing) counted as skipped; it is
    now posted as usual. Skip-rule figures moved in the fourth decimal at most.

## Caveats

- Quotes are proxies from trades (last sell / last buy), not the book. 3.5% of
  BTC fills see a "crossed" proxy (ask below bid), and 7.8% a zero one.
- The trade-through rule ignores queue position.
- Fills from consecutive seconds overlap, so each day's fills are not independent;
  the intervals resample whole days.
- One month, one regime (September–October 2026), two symbols.
- 144 variants are logged in `runs.csv`:
  - 96 indicator × horizon × symbol ICs;
  - 48 score × horizon × skip-quantile × symbol cells, over two models.

  The winsorized model and the selection-gain measure were added after the first run
  was seen. Nothing here is a tested claim.

## If this becomes a phase

The one candidate worth pre-registering is **book-depth imbalance (±1%) as a filter
on passive entries for horizons of 60 s and more**, judged on mean markout, not rank
IC, on fresh days. A 5 s toxicity skip is real but too small to matter after fees.
