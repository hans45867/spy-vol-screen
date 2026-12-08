---
name: btc-vol-arbitrage-scanner
description: A time-split-aware volatility screen and cost-sensitivity tool for Deribit BTC options. It fetches data, calibrates realized-volatility estimators on train/validation only, screens IV against a frozen fair-vol benchmark with FDR control, estimates trading costs, runs a scenario simulation of delta-hedged positions, independently re-checks the numbers, and writes an auditable report. Two human approval gates.
---

# BTC Volatility Screen and Cost-Sensitivity Tool

## 1. Scope
For a desk quant who wants to rank Deribit BTC options by how far their implied volatility
(IV) sits from a realized-volatility benchmark, see how much of that gap survives trading
costs, and see how a delta-hedged book of the flagged contracts would have behaved under
stated assumptions.

What it does not do: it does not establish that an option is mispriced, and its P&L is a
**scenario simulation**, not a causal historical backtest. The contracts and their IV come
from one snapshot taken after the simulated period, and no historical option prices are
used. Report it as such in every narrative.

All numbers come from the `volarb` package (`src/volarb`). The agent runs the commands below,
waits at the gates, and writes narrative only from the generated files.

## 2. Inputs and dependencies
- Python 3.10+, `pip install -r requirements.txt && pip install -e .`
- Config: `config/published_run_volarb_20261118.yaml` (template for live runs) or
  `config/example_synthetic.yaml` (offline example). Paths are relative to the config file.
- Sources (no keys): Deribit public API, Yahoo Finance (BTC-USD, ^VIX), FRED (DGS3MO, DGS1).
- Approvals: explicit text approval at Gate A and Gate B, bound to SHA-256 hashes.

## 3. Procedure

### Phase 1: configuration and Gate A (before any fetch)
1. Validate the config (`volarb` raises `ConfigError`, exit code 4, on a bad split or weights).
2. Present the plan: time split, universe filters, cost parameters, scenarios.
3. **Wait** for the user's Gate A approval; record it with the config's SHA-256.

### Phase 2: data acquisition (after Gate A)
1. `volarb fetch --config <cfg> --data-dir runs/<run_id>/raw`
2. Every file is hashed and logged in `fetch_log.jsonl`; `snapshot_meta.json` records the
   option snapshot time.
3. If any BTC input cannot be fetched after retries, the command stops with
   `RequiredDataError` (exit code 2). Do not forward-fill, substitute or continue.

### Phase 3: calibration and Gate B (before the test window is read)
1. `volarb calibrate --config <cfg> --data-dir runs/<run_id>/raw --out runs/<run_id>`
   fits on train, evaluates on validation, never reads data on or after `test_start`, and
   writes `estimators.csv`, `n_trials.log`, `frozen_params.json`.
2. Present the evidence and state its limits: `val_rmse` is agreement with trailing realized
   vol (not a forecast test); `forecast_rmse_val` is the predictive error on validation.
3. **Wait** for Gate B approval (including the blend weights); record it with the hashes in
   `frozen_params.json`. Any change after this point must be reported as a sensitivity.

### Phase 4: screen, scenario simulation, checks, report (after Gate B)
1. `volarb run --config <cfg> --data-dir runs/<run_id>/raw --out runs/<run_id>`
2. The screen ranks by |z| then net edge after costs and drops net edge <= 0. It reports
   Benjamini-Hochberg q-values; say plainly when nothing is significant.
3. The scenario simulation runs the official, frictionless, 3x-cost and weekly-hedge
   scenarios (the cost-sensitivity matrix) with `net = gross + interest - costs` per row.
4. `recompute.py` re-derives fair vol, divergences, z, q, costs, the P&L identity and the
   official-scenario marks independently. A failed check stops the run (exit code 3).
5. `analytical_note.md` and `arb_report.xlsx` are generated; interpretive sentences (for
   example about jump days) are chosen from the signs of the numbers.

## 4. Checks and failure handling
- **Time split.** Calibration input must end before `test_start` (asserted; tested).
- **Required data.** Missing, empty, truncated or gappy BTC data stops the run with exit code 2.
- **No parametric leakage.** Numbers come only from code over hashed inputs; narrative may
  only cite files in the output directory.
- **Filters.** Quotes failing spread, open-interest, volume or quote-age filters are excluded
  from the screen and counted in `scan_facts.json`.
- **Wording.** Call the P&L a scenario simulation; call the pricing and inversion results
  consistency checks; do not present them as predictive evidence or as proof of arbitrage.

## 5. Outputs (in `runs/<run_id>/`)
`analytical_note.md`, `arb_report.xlsx`, `tickets.csv`, `screen_universe.csv`,
`cost_sensitivity.csv`, `scenario_daily.csv`, `per_ticket.csv`, `jump_days.csv`,
`checks.json`, `data_manifest.json`, `frozen_params.json`, `estimators.csv`, `n_trials.log`.

## 6. Attribution and limitations
Built for the HKUST Finance x AI WorkSwarm final project (openJiuwen/WorkSwarm). Limitations:
Deribit gives only a current snapshot; fair vol is flat across strikes; 252-day annualization
(see the README's sensitivity); US Treasury financing with no BTC borrow fee; Deribit fees and
counterparty risk not modelled. See `docs/ERRATA_volarb_20261118.md` for corrections to the
first published run.
