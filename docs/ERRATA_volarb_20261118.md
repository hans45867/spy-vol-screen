# Errata and qualifications: published run `volarb_20261118`

This document lists what is wrong or overstated in the analytical note and workbook first
published in this repository (now kept unchanged in
[`outputs/archive/volarb_20261118_as_published`](../outputs/archive/volarb_20261118_as_published)),
and what replaces it. The corrected outputs are in
[`outputs/volarb_20261118_corrected`](../outputs/volarb_20261118_corrected); they were produced
by `volarb` 1.0.0 from the same cached payloads, with the same tickets and parameters.

| # | published statement | correction |
|---|---|---|
| E1 | Net P&L -28,443.46 USD (gross -2,884.20, costs 5,931.66) | Sign-convention defect. Corrected net -9,634.28 USD |
| E2 | "losses are concentrated on jump/high-tail days"; jump-day P&L +27,443.75; non-jump mean -86.98 | The published numbers say the opposite of the sentence; corrected numbers support it |
| E3 | "Backtest" / "historical backtest" | A scenario simulation with contracts and IV taken from a later snapshot |
| E4 | Reverse-vol check and pricing-model "calibration" as model evidence | Numerical consistency checks; they do not show predictive ability |
| E5 | "0 significant at q <= 0.05 (min q 0.607)" | The conclusion holds; the smallest q over the screened universe is 0.113 |
| E6 | Code in the repository | The published scripts did not produce the published outputs |

## E1. Sign convention and unitemized interest

The published engine (`provenance/volarb_20261118/scripts/backtest_engine.py`) booked a long
option position under the `short_vol` label: the option leg had no side sign, the hedge was
the long-option hedge, fills were reversed, every position paid the premium, and hedge cash
was booked as an outflow for both buys and sells. Interest on that cash balance was included
in net without its own column, so net did not equal gross minus costs: the gap was
**-19,627.60 USD**, spread over 326 of 327 days.

The corrected accounting (audited in run `volarb_20261122`, ported to `volarb.simulate`) uses
s = -1 for a short position: option leg s * dV, hedge -s * delta, seller receives the premium
and the bid, buyer pays the ask, hedge cash signed, interest itemized, and
`net = gross + interest - costs` on every row (independent check R5).

| official scenario, 25 tickets, 327 days | published | corrected |
|---|---|---|
| gross trading P&L | -2,884.20 | +2,884.20 |
| interest on cash | (hidden in net: -19,627.60) | -6,567.64 |
| hedge costs | 5,767.88 | 5,767.88 |
| option spread (entry + exit) | 131.28 (entry only) | 150.46 (131.28 + 19.18) |
| commission / impact | 32.50 / 0.00 | 32.50 / 0.00 |
| **net** | **-28,443.46** | **-9,634.28** |
| annualized Sharpe (net, daily, sqrt 252) | -2.387 | -0.759 |
| max drawdown | -39,503.39 | -11,725.67 |

The change from -28,443.46 to -9,634.28 is an accounting correction on the same positions,
not an improvement in the strategy. The corrected result is still a loss, and interest
(-6,567.64) is larger in size than gross trading P&L (+2,884.20); see E3 and the README's
limitations on financing.

## E2. Jump days

Jump day: |BTC daily return| >= max(2 x 21-day sigma, 5%). Both runs have the same 14 jump
days.

| | published engine | corrected engine |
|---|---|---|
| P&L on the 14 jump days | **+27,443.75** (14 of 14 positive) | **-30,740.03** (14 of 14 negative) |
| P&L on the other 313 days | -55,887.21 | +21,105.74 |
| mean per non-jump day | -178.55 | +67.43 |
| mean per day, all 327 days | -86.98 | -29.46 |
| total | -28,443.46 | -9,634.28 |

The published note said losses concentrate on jump days, while its own workbook showed every
jump day profitable and the losses on ordinary days. The published "non-jump mean -86.98" was
the all-day mean: the published overlay compared `datetime.date` objects with ISO strings,
so no day was ever excluded. Gains on jumps and steady losses in between are the profile of a
long-gamma book, which is what the sign defect (E1) produced.

With the corrected accounting the book is short volatility as labelled: it earns about 67 USD
on an ordinary day and loses on every jump day, 2,196 USD on average (worst -6,584.65). In
the corrected run the losses are concentrated on jump days, and the generated note now
chooses this sentence from the signs of the numbers, so it cannot contradict the tables.

## E3. Scenario simulation, not a backtest

The 25 contracts were selected from the Deribit snapshot of 2026-11-18, two days after the
test window ended. Each was assumed entered on its listing date (as early as 2025-12-25)
and marked at a constant IV equal to its 2026-11-18 mark IV. No historical option prices
exist in the data. The P&L therefore answers "how would these positions, chosen with later
information, have behaved along the realized BTC path under these assumptions", not "what
would a trader following the rule have earned". All references to a backtest are replaced by
"scenario simulation", and the project is positioned as a volatility-screening and
cost-sensitivity tool. A profitable arbitrage was not found and is not claimed.

## E4. Consistency checks vs predictive evidence

- *Reverse-vol check.* Black-Scholes is used both to price at fair vol and to invert, so the
  recovered IV equals the input by construction (largest error 1e-8 vol points). The
  binomial, trinomial and Monte-Carlo comparisons show the engines agree. These checks
  confirm the code is internally consistent; they say nothing about whether fair vol
  forecasts realized volatility or whether an option is mispriced.
- *Estimator selection.* The published metric was RMSE against trailing 21-day
  close-to-close vol on the same dates, a measure of agreement (close_to_close scores 0
  because it is the benchmark). The corrected run adds `forecast_rmse_val`: error in
  predicting realized vol over the next 21 days, on the validation window only.

  | estimator (BTC, validation 2023-01..2024-06) | published metric (agreement) | forecast RMSE, next 21 days |
  |---|---|---|
  | close_to_close | 0.0000 | 0.1508 |
  | parkinson | 0.0462 | 0.1385 |
  | garman_klass | 0.0637 | 0.1393 |
  | yang_zhang | 0.0478 | 0.1397 |
  | ewma (selected) | 0.0433 | 0.1419 |
  | garch | 0.2107 | 0.2173 |

  Every estimator misses next-month realized vol by about 14 vol points, more than the
  average IV-minus-fair-vol gap the screen acts on (9.75 vol points). EWMA's selection is
  not supported by forecast accuracy.
- *Annualization.* Fair vol annualizes daily BTC vol with 252 days while option time uses
  365-day years. With 365 days fair vol rises from 0.378 to 0.455, the mean divergence falls
  from 9.75 to 2.06 vol points, 17 of 26 tickets become long vol, and the official scenario
  turns from -9,634 to +7,838 USD, mostly through interest (+8,428). z-scores and q-values do
  not change. This is reported as a sensitivity
  ([`outputs/volarb_20261118_sensitivity_ann365`](../outputs/volarb_20261118_sensitivity_ann365)),
  not adopted, because changing a convention after seeing test-window results would be
  tuning. It shows that the sign of the "IV is rich" signal and of the scenario P&L depend on
  a convention and on financing assumptions.

## E5. Smallest q-value

"0 significant at q <= 0.05 (min q 0.607)" quoted the smallest q among the 25 tickets. Over
all 26 screened instruments the smallest q is 0.113 (BTC-25DEC26-40000-P, the one material
divergence, dropped because its net edge after costs is negative). No instrument is
significant at 5% either way.

## E6. Code in the repository

The four scripts previously in `scripts/` (`fetch_raw_data.py` and three helpers) came from
an earlier, separate attempt with different filters (spread <= 150 bps, OI >= 100, quote age
<= 300 s) and a different project directory. They did not produce the published outputs and
have been removed. The scripts that did are in [`provenance/`](../provenance), and the
maintained implementation is `src/volarb`.

## Unchanged

The screen itself reproduces exactly: same 26-instrument universe, same 25 tickets in the
same order with the same entry dates, z and q within 4e-12, fair vol 0.378059 (EWMA 0.379133,
Yang-Zhang 0.376985, lambda 0.92), regime normal (VIX 23.74), 1 material divergence,
0 significant after Benjamini-Hochberg.
