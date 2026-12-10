# Results summary (development days)

> Development days 1-40 only: where models and thresholds were chosen. These
> are **not** the pre-registered test; that is the holdout (days 41-60).

## Pre-registered sign models (H1-H3)

Mean daily Spearman IC of `expected sign x feature` over 35 walk-forward test days, with the 95% block-bootstrap interval. Positive = the expected direction. **Bold**: interval excludes zero.

| model | symbol | market | 1 s | 5 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|---|---|---|
| sign:flow_1s | BTCUSDT | futures | **-0.064** [-0.095, -0.036] | +0.012 [-0.012, +0.033] | **+0.026** [+0.021, +0.031] | **+0.021** [+0.017, +0.024] | **+0.007** [+0.002, +0.012] |
| sign:flow_1s | BTCUSDT | spot | **-0.085** [-0.120, -0.053] | +0.024 [-0.009, +0.052] | **+0.052** [+0.042, +0.061] | **+0.044** [+0.038, +0.050] | **+0.022** [+0.018, +0.026] |
| sign:flow_1s | ETHUSDT | futures | **-0.039** [-0.065, -0.016] | **+0.017** [+0.001, +0.030] | **+0.017** [+0.014, +0.019] | **+0.011** [+0.009, +0.014] | +0.003 [-0.002, +0.007] |
| sign:flow_1s | ETHUSDT | spot | **+0.058** [+0.033, +0.081] | **+0.083** [+0.066, +0.098] | **+0.051** [+0.048, +0.055] | **+0.037** [+0.033, +0.040] | **+0.018** [+0.014, +0.022] |
| sign:flow_30s | BTCUSDT | futures | **+0.041** [+0.037, +0.044] | **+0.054** [+0.044, +0.064] | **+0.026** [+0.015, +0.039] | **+0.018** [+0.008, +0.028] | -0.005 [-0.014, +0.004] |
| sign:flow_30s | BTCUSDT | spot | **+0.054** [+0.049, +0.058] | **+0.089** [+0.079, +0.098] | **+0.066** [+0.051, +0.082] | **+0.049** [+0.035, +0.063] | **+0.016** [+0.006, +0.026] |
| sign:flow_30s | ETHUSDT | futures | **+0.023** [+0.019, +0.027] | **+0.024** [+0.016, +0.032] | +0.002 [-0.003, +0.008] | -0.005 [-0.011, +0.001] | **-0.013** [-0.022, -0.005] |
| sign:flow_30s | ETHUSDT | spot | **+0.038** [+0.036, +0.041] | **+0.047** [+0.041, +0.054] | **+0.020** [+0.011, +0.029] | **+0.012** [+0.005, +0.021] | -0.006 [-0.014, +0.002] |
| sign:flow_5s | BTCUSDT | futures | **+0.068** [+0.056, +0.078] | **+0.091** [+0.082, +0.100] | **+0.048** [+0.041, +0.057] | **+0.033** [+0.027, +0.041] | **+0.010** [+0.004, +0.016] |
| sign:flow_5s | BTCUSDT | spot | **+0.079** [+0.061, +0.094] | **+0.134** [+0.119, +0.147] | **+0.093** [+0.083, +0.104] | **+0.070** [+0.060, +0.080] | **+0.032** [+0.025, +0.039] |
| sign:flow_5s | ETHUSDT | futures | **+0.053** [+0.045, +0.060] | **+0.056** [+0.048, +0.063] | **+0.023** [+0.018, +0.028] | **+0.013** [+0.009, +0.017] | +0.002 [-0.004, +0.008] |
| sign:flow_5s | ETHUSDT | spot | **+0.075** [+0.060, +0.087] | **+0.088** [+0.078, +0.098] | **+0.053** [+0.047, +0.058] | **+0.037** [+0.031, +0.042] | **+0.014** [+0.009, +0.020] |
| sign:flow_60s | BTCUSDT | futures | **+0.024** [+0.021, +0.027] | **+0.033** [+0.024, +0.042] | **+0.016** [+0.006, +0.027] | +0.006 [-0.004, +0.016] | **-0.015** [-0.026, -0.004] |
| sign:flow_60s | BTCUSDT | spot | **+0.034** [+0.031, +0.038] | **+0.058** [+0.049, +0.066] | **+0.044** [+0.031, +0.058] | **+0.031** [+0.018, +0.044] | +0.004 [-0.006, +0.015] |
| sign:flow_60s | ETHUSDT | futures | **+0.010** [+0.006, +0.013] | **+0.010** [+0.004, +0.016] | **-0.006** [-0.011, -0.002] | **-0.012** [-0.019, -0.005] | **-0.021** [-0.032, -0.010] |
| sign:flow_60s | ETHUSDT | spot | **+0.019** [+0.016, +0.022] | **+0.024** [+0.018, +0.031] | **+0.007** [+0.000, +0.015] | +0.001 [-0.005, +0.009] | **-0.014** [-0.024, -0.004] |
| sign:basis_z | BTCUSDT | futures | **-0.040** [-0.045, -0.035] | **-0.036** [-0.042, -0.029] | **-0.010** [-0.016, -0.004] | **-0.008** [-0.014, -0.002] | -0.005 [-0.015, +0.004] |
| sign:basis_z | ETHUSDT | futures | **-0.023** [-0.026, -0.019] | **-0.009** [-0.012, -0.006] | +0.001 [-0.004, +0.005] | -0.000 [-0.006, +0.005] | +0.001 [-0.009, +0.010] |
| sign:large_rev | BTCUSDT | futures | -0.001 [-0.003, +0.001] | -0.001 [-0.005, +0.003] | +0.004 [-0.003, +0.010] | +0.008 [-0.001, +0.017] | +0.014 [-0.002, +0.029] |
| sign:large_rev | BTCUSDT | spot | -0.001 [-0.003, +0.002] | -0.002 [-0.005, +0.002] | +0.004 [-0.002, +0.011] | **+0.009** [+0.001, +0.016] | +0.012 [-0.004, +0.028] |
| sign:large_rev | ETHUSDT | futures | **+0.005** [+0.003, +0.006] | **+0.006** [+0.004, +0.008] | **+0.009** [+0.004, +0.013] | **+0.012** [+0.005, +0.018] | **+0.012** [+0.002, +0.024] |
| sign:large_rev | ETHUSDT | spot | **+0.004** [+0.002, +0.005] | **+0.004** [+0.001, +0.006] | +0.005 [-0.000, +0.011] | +0.005 [-0.002, +0.013] | **+0.015** [+0.001, +0.029] |

## Ridge on all features

| model | symbol | market | 1 s | 5 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|---|---|---|
| ridge:all | BTCUSDT | futures | +0.015 [-0.011, +0.037] | **+0.077** [+0.063, +0.090] | **+0.050** [+0.043, +0.057] | **+0.037** [+0.030, +0.044] | **+0.020** [+0.010, +0.029] |
| ridge:all | BTCUSDT | spot | **+0.122** [+0.094, +0.148] | **+0.215** [+0.194, +0.234] | **+0.159** [+0.143, +0.175] | **+0.124** [+0.109, +0.140] | **+0.059** [+0.048, +0.071] |
| ridge:all | ETHUSDT | futures | +0.016 [-0.004, +0.033] | **+0.052** [+0.044, +0.059] | **+0.026** [+0.021, +0.031] | **+0.016** [+0.011, +0.021] | +0.004 [-0.005, +0.014] |
| ridge:all | ETHUSDT | spot | **+0.202** [+0.179, +0.224] | **+0.204** [+0.194, +0.213] | **+0.114** [+0.104, +0.124] | **+0.084** [+0.076, +0.093] | **+0.034** [+0.026, +0.043] |

## One-variable OLS (exploratory: sign learned from data)

| model | symbol | market | 1 s | 5 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|---|---|---|
| ols:basis_z | BTCUSDT | futures | **+0.040** [+0.035, +0.045] | **+0.036** [+0.029, +0.042] | **+0.010** [+0.004, +0.016] | **+0.008** [+0.002, +0.014] | +0.005 [-0.004, +0.015] |
| ols:basis_z | BTCUSDT | spot | **+0.158** [+0.141, +0.174] | **+0.210** [+0.195, +0.224] | **+0.144** [+0.128, +0.159] | **+0.112** [+0.098, +0.128] | **+0.058** [+0.047, +0.069] |
| ols:basis_z | ETHUSDT | futures | **+0.023** [+0.019, +0.026] | +0.003 [-0.002, +0.007] | -0.003 [-0.007, +0.002] | -0.002 [-0.008, +0.003] | +0.001 [-0.008, +0.010] |
| ols:basis_z | ETHUSDT | spot | **+0.209** [+0.192, +0.225] | **+0.195** [+0.188, +0.203] | **+0.106** [+0.097, +0.116] | **+0.079** [+0.071, +0.088] | **+0.038** [+0.028, +0.048] |
| ols:flow_1s | BTCUSDT | futures | **-0.064** [-0.095, -0.036] | +0.012 [-0.012, +0.033] | **+0.026** [+0.021, +0.031] | **+0.021** [+0.017, +0.024] | +0.005 [-0.000, +0.010] |
| ols:flow_1s | BTCUSDT | spot | **-0.085** [-0.120, -0.053] | +0.024 [-0.009, +0.052] | **+0.052** [+0.042, +0.061] | **+0.044** [+0.038, +0.050] | **+0.022** [+0.018, +0.026] |
| ols:flow_1s | ETHUSDT | futures | **-0.039** [-0.065, -0.016] | **+0.017** [+0.001, +0.030] | **+0.017** [+0.014, +0.019] | **+0.011** [+0.009, +0.014] | +0.003 [-0.002, +0.007] |
| ols:flow_1s | ETHUSDT | spot | **+0.058** [+0.033, +0.081] | **+0.083** [+0.066, +0.098] | **+0.051** [+0.048, +0.055] | **+0.037** [+0.033, +0.040] | **+0.018** [+0.014, +0.022] |
| ols:flow_30s | BTCUSDT | futures | **+0.041** [+0.037, +0.044] | **+0.054** [+0.044, +0.064] | **+0.026** [+0.015, +0.039] | **+0.018** [+0.008, +0.028] | -0.009 [-0.018, +0.000] |
| ols:flow_30s | BTCUSDT | spot | **+0.054** [+0.049, +0.058] | **+0.089** [+0.079, +0.098] | **+0.066** [+0.051, +0.082] | **+0.049** [+0.035, +0.063] | **+0.016** [+0.006, +0.026] |
| ols:flow_30s | ETHUSDT | futures | **+0.023** [+0.019, +0.027] | **+0.024** [+0.016, +0.032] | +0.002 [-0.003, +0.008] | -0.005 [-0.011, +0.001] | -0.001 [-0.011, +0.009] |
| ols:flow_30s | ETHUSDT | spot | **+0.038** [+0.036, +0.041] | **+0.047** [+0.041, +0.054] | **+0.020** [+0.011, +0.029] | **+0.012** [+0.005, +0.021] | -0.006 [-0.014, +0.002] |
| ols:flow_5s | BTCUSDT | futures | **+0.068** [+0.056, +0.078] | **+0.091** [+0.082, +0.100] | **+0.048** [+0.041, +0.057] | **+0.033** [+0.027, +0.041] | **+0.010** [+0.004, +0.016] |
| ols:flow_5s | BTCUSDT | spot | **+0.079** [+0.061, +0.094] | **+0.134** [+0.119, +0.147] | **+0.093** [+0.083, +0.104] | **+0.070** [+0.060, +0.080] | **+0.032** [+0.025, +0.039] |
| ols:flow_5s | ETHUSDT | futures | **+0.053** [+0.045, +0.060] | **+0.056** [+0.048, +0.063] | **+0.023** [+0.018, +0.028] | **+0.013** [+0.009, +0.017] | +0.002 [-0.004, +0.008] |
| ols:flow_5s | ETHUSDT | spot | **+0.075** [+0.060, +0.087] | **+0.088** [+0.078, +0.098] | **+0.053** [+0.047, +0.058] | **+0.037** [+0.031, +0.042] | **+0.014** [+0.009, +0.020] |
| ols:flow_60s | BTCUSDT | futures | **+0.024** [+0.021, +0.027] | **+0.033** [+0.024, +0.042] | **+0.016** [+0.006, +0.027] | +0.006 [-0.004, +0.016] | +0.007 [-0.005, +0.018] |
| ols:flow_60s | BTCUSDT | spot | **+0.034** [+0.031, +0.038] | **+0.058** [+0.049, +0.066] | **+0.044** [+0.031, +0.058] | **+0.031** [+0.018, +0.044] | +0.004 [-0.006, +0.015] |
| ols:flow_60s | ETHUSDT | futures | **+0.010** [+0.006, +0.013] | **+0.010** [+0.004, +0.016] | **-0.006** [-0.011, -0.001] | **+0.012** [+0.005, +0.019] | **+0.016** [+0.004, +0.027] |
| ols:flow_60s | ETHUSDT | spot | **+0.019** [+0.016, +0.022] | **+0.024** [+0.018, +0.031] | **+0.007** [+0.000, +0.015] | +0.001 [-0.005, +0.009] | **-0.016** [-0.026, -0.007] |
| ols:large_rev | BTCUSDT | futures | +0.001 [-0.001, +0.004] | +0.001 [-0.003, +0.005] | +0.004 [-0.003, +0.010] | **+0.010** [+0.001, +0.018] | +0.014 [-0.002, +0.029] |
| ols:large_rev | BTCUSDT | spot | -0.002 [-0.004, +0.000] | -0.003 [-0.007, +0.000] | +0.004 [-0.002, +0.011] | **+0.009** [+0.001, +0.016] | +0.005 [-0.012, +0.022] |
| ols:large_rev | ETHUSDT | futures | **-0.004** [-0.005, -0.002] | -0.002 [-0.005, +0.001] | +0.002 [-0.003, +0.008] | **-0.009** [-0.015, -0.002] | -0.011 [-0.022, +0.000] |
| ols:large_rev | ETHUSDT | spot | +0.001 [-0.002, +0.003] | +0.001 [-0.002, +0.004] | **+0.007** [+0.001, +0.012] | +0.004 [-0.004, +0.011] | **-0.017** [-0.031, -0.004] |

## Strategy search (costs: taker fee + half spread)

40 variants. Gross P&L positive in 36, net positive in 0. P&L per day on 1 unit of notional; turnover = notional traded per day in units of the position.

Top variants by net daily Sharpe:

| model | symbol | market | horizon_s | quantile | gross bps/day | net bps/day | net 2x cost bps/day | daily Sharpe net | turnover/day |
|---|---|---|---|---|---|---|---|---|---|
| ridge:all | BTCUSDT | futures | 300 | 0.999 | 2.95 | -28.57 | -60.08 | -0.261 | 6.3 |
| ridge:all | BTCUSDT | futures | 60 | 0.999 | 7.62 | -217.96 | -443.54 | -0.279 | 45.1 |
| ridge:all | ETHUSDT | spot | 300 | 0.999 | 16.07 | -30.47 | -77.02 | -0.337 | 4.6 |
| ridge:all | BTCUSDT | futures | 5 | 0.999 | 3.98 | -225.13 | -454.24 | -0.355 | 45.8 |
| ridge:all | BTCUSDT | futures | 30 | 0.999 | 3.39 | -28.13 | -59.64 | -0.362 | 6.3 |
| ridge:all | ETHUSDT | futures | 30 | 0.999 | -2.71 | -25.75 | -48.78 | -0.384 | 4.6 |
| ridge:all | BTCUSDT | futures | 1 | 0.999 | 16.17 | -1973.94 | -3964.05 | -0.397 | 397.5 |
| ridge:all | ETHUSDT | futures | 300 | 0.999 | -2.07 | -89.5 | -176.93 | -0.413 | 17.4 |

## Deflated Sharpe of the best variant

Best: `ridge:all|-|300s|thr=0.999|futures|BTCUSDT`. Daily Sharpe -0.261 over 34 days; expected maximum of 40 null variants SR0 = 2.897; skew -0.06, kurtosis 10.00; **DSR = 0.000**.

SR0 scales with the spread of Sharpe ratios across the variants tried (variance 1.75 here): variants that trade often and lose their edge to costs have large negative Sharpes, which widens that spread. The best variant's Sharpe is negative, so the conclusion does not hinge on SR0.

## Bid-ask bounce check

Sign-model IC on the standard label and on the label that starts one bar later (after the trade that set the feature). Horizons up to 5 s, where the bounce matters; every horizon is in `results/robustness_bounce.csv`.

| model | symbol | market | horizon_s | IC | IC skip-one-bar | skip lo | skip hi |
|---|---|---|---|---|---|---|---|
| sign:basis_z | BTCUSDT | futures | 1 | -0.04 | -0.0274 | -0.0306 | -0.0241 |
| sign:flow_1s | BTCUSDT | futures | 1 | -0.0641 | 0.0348 | 0.0276 | 0.0411 |
| sign:flow_30s | BTCUSDT | futures | 1 | 0.0406 | 0.0315 | 0.028 | 0.0348 |
| sign:flow_5s | BTCUSDT | futures | 1 | 0.0678 | 0.0595 | 0.055 | 0.0639 |
| sign:flow_60s | BTCUSDT | futures | 1 | 0.0244 | 0.0185 | 0.0152 | 0.0216 |
| sign:large_rev | BTCUSDT | futures | 1 | -0.0011 | 0.0014 | -0.0009 | 0.0036 |
| sign:basis_z | BTCUSDT | futures | 5 | -0.0356 | -0.0276 | -0.0337 | -0.0215 |
| sign:flow_1s | BTCUSDT | futures | 5 | 0.0123 | 0.0452 | 0.0405 | 0.0497 |
| sign:flow_30s | BTCUSDT | futures | 5 | 0.0538 | 0.0442 | 0.0344 | 0.0544 |
| sign:flow_5s | BTCUSDT | futures | 5 | 0.0913 | 0.0769 | 0.068 | 0.0856 |
| sign:flow_60s | BTCUSDT | futures | 5 | 0.033 | 0.027 | 0.0186 | 0.0356 |
| sign:large_rev | BTCUSDT | futures | 5 | -0.0013 | 0.0007 | -0.0034 | 0.0046 |
| sign:flow_1s | BTCUSDT | spot | 1 | -0.0853 | 0.0358 | 0.0245 | 0.0458 |
| sign:flow_30s | BTCUSDT | spot | 1 | 0.0537 | 0.0443 | 0.0401 | 0.0482 |
| sign:flow_5s | BTCUSDT | spot | 1 | 0.0787 | 0.0781 | 0.0697 | 0.0857 |
| sign:flow_60s | BTCUSDT | spot | 1 | 0.0345 | 0.0282 | 0.0247 | 0.0314 |
| sign:large_rev | BTCUSDT | spot | 1 | -0.0005 | 0.0002 | -0.0021 | 0.0027 |
| sign:flow_1s | BTCUSDT | spot | 5 | 0.0235 | 0.0728 | 0.0638 | 0.081 |
| sign:flow_30s | BTCUSDT | spot | 5 | 0.0887 | 0.077 | 0.0667 | 0.0867 |
| sign:flow_5s | BTCUSDT | spot | 5 | 0.1342 | 0.1212 | 0.111 | 0.131 |
| sign:flow_60s | BTCUSDT | spot | 5 | 0.0579 | 0.0502 | 0.0414 | 0.0586 |
| sign:large_rev | BTCUSDT | spot | 5 | -0.0018 | -0.001 | -0.0045 | 0.0027 |
| sign:basis_z | ETHUSDT | futures | 1 | -0.0228 | -0.014 | -0.0158 | -0.0121 |
| sign:flow_1s | ETHUSDT | futures | 1 | -0.0395 | 0.025 | 0.0194 | 0.0296 |
| sign:flow_30s | ETHUSDT | futures | 1 | 0.023 | 0.0148 | 0.0108 | 0.0188 |
| sign:flow_5s | ETHUSDT | futures | 1 | 0.0528 | 0.0397 | 0.0354 | 0.0438 |
| sign:flow_60s | ETHUSDT | futures | 1 | 0.0096 | 0.0047 | 0.0013 | 0.008 |
| sign:large_rev | ETHUSDT | futures | 1 | 0.0047 | 0.0063 | 0.005 | 0.0077 |
| sign:basis_z | ETHUSDT | futures | 5 | -0.0093 | -0.0053 | -0.0089 | -0.002 |
| sign:flow_1s | ETHUSDT | futures | 5 | 0.0166 | 0.0262 | 0.0225 | 0.0301 |
| sign:flow_30s | ETHUSDT | futures | 5 | 0.0239 | 0.0165 | 0.0096 | 0.024 |
| sign:flow_5s | ETHUSDT | futures | 5 | 0.0555 | 0.0404 | 0.0317 | 0.0497 |
| sign:flow_60s | ETHUSDT | futures | 5 | 0.0095 | 0.0052 | -0.0002 | 0.0107 |
| sign:large_rev | ETHUSDT | futures | 5 | 0.006 | 0.0071 | 0.005 | 0.0092 |
| sign:flow_1s | ETHUSDT | spot | 1 | 0.0577 | 0.0443 | 0.0341 | 0.0532 |
| sign:flow_30s | ETHUSDT | spot | 1 | 0.0382 | 0.0241 | 0.0209 | 0.0275 |
| sign:flow_5s | ETHUSDT | spot | 1 | 0.0746 | 0.0514 | 0.0448 | 0.0573 |
| sign:flow_60s | ETHUSDT | spot | 1 | 0.0193 | 0.0109 | 0.0078 | 0.0141 |
| sign:large_rev | ETHUSDT | spot | 1 | 0.0036 | 0.0036 | 0.0018 | 0.0055 |
| sign:flow_1s | ETHUSDT | spot | 5 | 0.0834 | 0.0595 | 0.0525 | 0.0656 |
| sign:flow_30s | ETHUSDT | spot | 5 | 0.0472 | 0.0349 | 0.028 | 0.0423 |
| sign:flow_5s | ETHUSDT | spot | 5 | 0.0885 | 0.0667 | 0.0609 | 0.0721 |
| sign:flow_60s | ETHUSDT | spot | 5 | 0.0241 | 0.0168 | 0.0109 | 0.0231 |
| sign:large_rev | ETHUSDT | spot | 5 | 0.0036 | 0.0038 | 0.0014 | 0.0063 |

## By volatility tercile (60 s horizon, mean daily IC)

| model | symbol | market | low | mid | high |
|---|---|---|---|---|---|
| ols:basis_z | BTCUSDT | futures | 0.0151 | 0.0065 | 0.0026 |
| ols:basis_z | BTCUSDT | spot | 0.1582 | 0.1113 | 0.0716 |
| ols:basis_z | ETHUSDT | futures | -0.0074 | -0.002 | 0.0017 |
| ols:basis_z | ETHUSDT | spot | 0.0983 | 0.0741 | 0.0675 |
| ols:flow_1s | BTCUSDT | futures | 0.0231 | 0.0217 | 0.018 |
| ols:flow_1s | BTCUSDT | spot | 0.0533 | 0.045 | 0.0344 |
| ols:flow_1s | ETHUSDT | futures | 0.0116 | 0.0128 | 0.0093 |
| ols:flow_1s | ETHUSDT | spot | 0.0377 | 0.0399 | 0.0325 |
| ols:flow_30s | BTCUSDT | futures | 0.0436 | 0.0103 | 0.0014 |
| ols:flow_30s | BTCUSDT | spot | 0.0873 | 0.045 | 0.0166 |
| ols:flow_30s | ETHUSDT | futures | 0.0001 | -0.0044 | -0.0102 |
| ols:flow_30s | ETHUSDT | spot | 0.0267 | 0.0062 | 0.0051 |
| ols:flow_5s | BTCUSDT | futures | 0.053 | 0.0306 | 0.0183 |
| ols:flow_5s | BTCUSDT | spot | 0.0983 | 0.0716 | 0.0419 |
| ols:flow_5s | ETHUSDT | futures | 0.0211 | 0.0139 | 0.0054 |
| ols:flow_5s | ETHUSDT | spot | 0.0436 | 0.0381 | 0.0291 |
| ols:flow_60s | BTCUSDT | futures | 0.0284 | -0.0015 | -0.0075 |
| ols:flow_60s | BTCUSDT | spot | 0.0619 | 0.0279 | 0.0052 |
| ols:flow_60s | ETHUSDT | futures | 0.0113 | 0.011 | 0.0142 |
| ols:flow_60s | ETHUSDT | spot | 0.0096 | -0.0056 | 0.001 |
| ols:large_rev | BTCUSDT | futures | 0.0218 | 0.0027 | 0.0055 |
| ols:large_rev | BTCUSDT | spot | 0.0038 | 0.0073 | 0.0142 |
| ols:large_rev | ETHUSDT | futures | -0.0024 | -0.0092 | -0.014 |
| ols:large_rev | ETHUSDT | spot | 0.0102 | 0.002 | 0.0003 |
| ridge:all | BTCUSDT | futures | 0.0583 | 0.0312 | 0.0232 |
| ridge:all | BTCUSDT | spot | 0.175 | 0.1221 | 0.0798 |
| ridge:all | ETHUSDT | futures | 0.027 | 0.0152 | 0.0066 |
| ridge:all | ETHUSDT | spot | 0.1032 | 0.079 | 0.0718 |
| sign:basis_z | BTCUSDT | futures | -0.0151 | -0.0065 | -0.0026 |
| sign:basis_z | ETHUSDT | futures | 0.0028 | -0.0023 | -0.0017 |
| sign:flow_1s | BTCUSDT | futures | 0.0231 | 0.0217 | 0.018 |
| sign:flow_1s | BTCUSDT | spot | 0.0533 | 0.045 | 0.0344 |
| sign:flow_1s | ETHUSDT | futures | 0.0116 | 0.0128 | 0.0093 |
| sign:flow_1s | ETHUSDT | spot | 0.0377 | 0.0399 | 0.0325 |
| sign:flow_30s | BTCUSDT | futures | 0.0436 | 0.0103 | 0.0014 |
| sign:flow_30s | BTCUSDT | spot | 0.0873 | 0.045 | 0.0166 |
| sign:flow_30s | ETHUSDT | futures | 0.0001 | -0.0044 | -0.0102 |
| sign:flow_30s | ETHUSDT | spot | 0.0267 | 0.0062 | 0.0051 |
| sign:flow_5s | BTCUSDT | futures | 0.053 | 0.0306 | 0.0183 |
| sign:flow_5s | BTCUSDT | spot | 0.0983 | 0.0716 | 0.0419 |
| sign:flow_5s | ETHUSDT | futures | 0.0211 | 0.0139 | 0.0054 |
| sign:flow_5s | ETHUSDT | spot | 0.0436 | 0.0381 | 0.0291 |
| sign:flow_60s | BTCUSDT | futures | 0.0284 | -0.0015 | -0.0075 |
| sign:flow_60s | BTCUSDT | spot | 0.0619 | 0.0279 | 0.0052 |
| sign:flow_60s | ETHUSDT | futures | -0.0113 | -0.011 | -0.0142 |
| sign:flow_60s | ETHUSDT | spot | 0.0096 | -0.0056 | 0.001 |
| sign:large_rev | BTCUSDT | futures | 0.0132 | 0.0026 | 0.009 |
| sign:large_rev | BTCUSDT | spot | 0.0038 | 0.0073 | 0.0157 |
| sign:large_rev | ETHUSDT | futures | 0.0105 | 0.0145 | 0.0099 |
| sign:large_rev | ETHUSDT | spot | 0.0008 | 0.0151 | 0.0002 |

## Measured half spreads (development days)

| symbol | market | half spread bps |
|---|---|---|
| BTCUSDT | futures | 0.00623 |
| BTCUSDT | spot | 0.00062 |
| ETHUSDT | futures | 0.0214 |
| ETHUSDT | spot | 0.02129 |

---

Contains data from Binance Vision, CC BY-NC-SA 4.0.
