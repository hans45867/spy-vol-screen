---
name: spy-vol-screen
description: A time-split-aware volatility screen and cost-sensitivity tool for SPY options. It fetches a SPY option chain and market history, calibrates realized-volatility estimators on train/validation only, screens implied vol against a frozen fair-vol benchmark with FDR control, estimates what each candidate would cost to trade, replays the flagged trades as a delta-hedged scenario, independently re-checks the numbers, and writes an auditable report. Two human approval gates.
---

# SPY Volatility Screen and Cost-Sensitivity Tool

## 1. Scope
For a student or desk quant who wants to rank listed SPY options by how far their implied
volatility (IV) sits from a realized-volatility benchmark, see how much of that gap
survives bid-ask spreads, hedging costs and commissions, and see how a delta-hedged book of
the flagged trades would have behaved under stated assumptions.

What it does not do: it does not establish that an option is mispriced, and its P&L is a
**scenario replay**, not a causal historical backtest. The contracts and their IV come from
one snapshot taken after the simulated period, no historical option prices are used, and
each ticket is replayed as a rolling trade of the same moneyness and tenor held at the
snapshot IV. Report it as such in every narrative.

All numbers come from the `volarb` package (`src/volarb`). The agent runs the commands below,
waits at the gates, and writes narrative only from the generated files.

## 2. Inputs and dependencies
- Python 3.10+, `pip install -r requirements.txt && pip install -e .`
- Config: `config/spy_live.yaml` (template for live runs) or `config/example_synthetic.yaml`
  (offline example). Paths are relative to the config file.
- Sources (no keys): Yahoo Finance via `yfinance` (SPY option chain, SPY daily history and
  dividends, ^VIX) and FRED (DGS3MO, DGS1).
- Fetch during US market hours; outside them Yahoo often shows zero bids.
- Approvals: explicit text approval at Gate A and Gate B, bound to SHA-256 hashes.

## 3. Procedure

### Phase 1: configuration and Gate A (before any fetch)
1. Validate the config (`volarb` raises `ConfigError`, exit code 4, on a bad split, weights
   or scan filter).
2. Present the plan: time split (with `test_end` on or before the last full trading day
   before the snapshot), universe filters (expiry window, moneyness band, out-of-the-money
   only, liquidity), cost parameters, scenarios.
3. **Wait** for the user's Gate A approval; record it with the config's SHA-256.

### Phase 2: data acquisition (after Gate A)
1. `volarb fetch --config <cfg> --data-dir runs/<run_id>/raw`
2. Every file is hashed and logged in `fetch_log.jsonl`; `snapshot_meta.json` records the
   option-chain snapshot time.
3. If any input cannot be fetched after retries, or the chain has no two-sided quotes, the
   command stops with `RequiredDataError` (exit code 2). Do not forward-fill, substitute or
   continue.

### Phase 3: calibration and Gate B (before the test window is read)
1. `volarb calibrate --config <cfg> --data-dir runs/<run_id>/raw --out runs/<run_id>`
   fits on train, evaluates on validation, never reads data on or after `test_start`, and
   writes `estimators.csv`, `n_trials.log`, `frozen_params.json`.
2. Present the evidence and state its limits: `val_rmse` is agreement with trailing realized
   vol (not a forecast test); `forecast_rmse_val` is the predictive error on validation.
3. **Wait** for Gate B approval (including the blend weights); record it with the hashes in
   `frozen_params.json`. Any change after this point must be reported as a sensitivity.

### Phase 4: screen, scenario replay, checks, report (after Gate B)
1. `volarb run --config <cfg> --data-dir runs/<run_id>/raw --out runs/<run_id>`
2. The screen computes each contract's IV from its bid/ask mid (Black-Scholes-Merton with
   the trailing dividend yield), ranks by |z| then net edge after costs, drops net edge
   <= 0 and keeps the top `max_tickets`. It reports Benjamini-Hochberg q-values; say plainly
   when nothing is significant, and that the flat benchmark reads the index skew as
   divergence (low-strike puts dominate the extremes).
3. The scenario replay runs the official, frictionless, 3x-cost and weekly-hedge scenarios
   with `net = gross + dividends + interest - costs` per row. Quote the note's comparison of
   VIX at the snapshot with its test-window average when interpreting the P&L.
4. `recompute.py` re-derives the dividend yield, fair vol, every IV, divergences, z, q,
   costs, the P&L identity and the official-scenario replay independently. A failed check
   stops the run (exit code 3).
5. `analytical_note.md` and `arb_report.xlsx` are generated; interpretive sentences (jump
   days, IV level) are chosen from the numbers.

## 4. Checks and failure handling
- **Time split.** Calibration input must end before `test_start` (asserted; tested).
- **Required data.** Missing, empty, truncated or gappy inputs, a chain for another
  underlying, or a chain without two-sided quotes stop the run with exit code 2.
- **No parametric leakage.** Numbers come only from code over hashed inputs; narrative may
  only cite files in the output directory.
- **Filters.** Quotes failing spread, open-interest, volume, quote-age, expiry, moneyness or
  out-of-the-money filters, or whose mid has no IV, are excluded and counted in
  `scan_facts.json`.
- **Wording.** Call the P&L a scenario replay; call the pricing and inversion results
  consistency checks; do not present them as predictive evidence or as proof of arbitrage.

## 5. Outputs (in `runs/<run_id>/`)
`analytical_note.md`, `arb_report.xlsx`, `tickets.csv`, `screen_universe.csv`,
`cost_sensitivity.csv`, `scenario_daily.csv`, `per_ticket.csv`, `jump_days.csv`,
`checks.json`, `data_manifest.json`, `frozen_params.json`, `estimators.csv`, `n_trials.log`.

## 6. Attribution and limitations
Built for the HKUST Finance x AI WorkSwarm final project (openJiuwen/WorkSwarm). Limitations:
Yahoo gives a delayed, unsynchronised snapshot and no listing dates; IVs and marks are
European-equivalent for American options; fair vol is flat across strikes; IV is held
constant at the snapshot level; pricing uses a continuous dividend yield while the hedge
receives the actual discrete dividends.
