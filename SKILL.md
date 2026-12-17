---
name: spy-vol-screen
version: 1.0.0
author: hans45867
description: Screens SPY options for implied volatility far from a realized-volatility benchmark, estimates what each would cost to trade, and replays the flagged trades as a delta-hedged scenario to show how costs change the result. Includes an offline demo on synthetic sample data. It is a learning and research tool, not a source of trading signals.
tags: [finance, options, volatility, SPY, cost-sensitivity, education]
---

# SPY Volatility Screen and Cost-Sensitivity Tool

## 0. Quick demo (offline, sample data): use this first
Use this path when the user mentions the sample data, the demo, or the example, or asks
what the skill does, or asks "what happens if trading costs triple?" without live data.
Example prompt: *"Using the sample data, what happens if trading costs triple?"*

The demo uses the fixed **synthetic** dataset in `examples/synthetic/data` with the
committed config `config/example_synthetic.yaml`. It needs no network and no approval
gates: nothing is downloaded and the parameters are fixed in the config. Say so in one
sentence.

1. Work from this skill's folder (the folder holding this SKILL.md); call it `<skill>`.
2. Check the dependencies: `python -c "import numpy, pandas, scipy, yaml, openpyxl, arch"`.
   If that fails, **ask the user before installing**, then run
   `python -m pip install -r <skill>/requirements.txt`.
3. Run `python <skill>/scripts/volarb_cli.py run --config <skill>/config/example_synthetic.yaml`.
   It takes about 20 seconds and writes `<skill>/runs/example_synthetic/`. If the user
   prefers another output folder, add `--out <folder>`.
4. Reply from the files only (`summary.json`, `cost_sensitivity.csv`, `tickets.csv`,
   `checks.json`, `analytical_note.md`). Use this shape:
   - First line: **Synthetic sample data. These prices are invented, so the results say
     nothing about real markets.**
   - The answer: the official scenario net vs the `cost_stress_3x` net (expected
     1,779.41 USD and -2,289.13 USD), and what the costs were (2,007.01 vs 6,021.03 USD).
   - One plain-English paragraph on ticket T001: why it made the list and what can be
     concluded. Copy the "Why T001 made the list" and "What we can conclude" paragraphs
     from section 4 of `analytical_note.md`, shortened if needed. Say that no contract
     was significant after the Benjamini-Hochberg correction at 5%.
   - Checks: "Independent checks: X passed, Y failed, Z skipped", naming every skipped
     check and its reason.
   - Where the files are: the output folder, `analytical_note.md` and `arb_report.xlsx`.
5. If the numbers differ from the expected ones in step 4, say so. They are listed in
   `examples/synthetic/expected/key_numbers.json`. Do not explain the difference away.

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

All numbers come from the `volarb` package in `src/volarb`, run through
`scripts/volarb_cli.py` (or `volarb ...` if the user ran `pip install -e .`). The agent
runs the commands below, waits at the gates and writes narrative only from the generated
files.

## 2. Inputs and dependencies
- Python 3.10+ and `requirements.txt`. Ask before installing anything.
- Config: `config/example_synthetic.yaml` (offline demo) or `config/spy_live.yaml`
  (template for live runs). Paths are relative to the config file.
- Live sources (no keys): Yahoo Finance via `yfinance` (SPY option chain, SPY daily history
  and dividends, ^VIX) and FRED (DGS3MO, DGS1).
- Fetch during US market hours; outside them Yahoo often shows zero bids.
- Approvals for live runs: explicit text approval at Gate A and Gate B, bound to SHA-256
  hashes.

## 3. Live procedure

### Phase 1: configuration and Gate A (before any fetch)
1. Validate the config (`ConfigError`, exit code 4, on a bad split, weights or scan filter).
2. Present the plan: time split (with `test_end` on or before the last full trading day
   before the snapshot), universe filters (expiry window, moneyness band, out-of-the-money
   only, liquidity), cost parameters, scenarios. Say that the fetch sends requests to
   Yahoo Finance and FRED.
3. **Wait** for the user's Gate A approval; record it with the config's SHA-256.

### Phase 2: data acquisition (after Gate A)
1. `python <skill>/scripts/volarb_cli.py fetch --config <cfg> --data-dir runs/<run_id>/raw`
2. Every file is hashed and logged in `fetch_log.jsonl`; `snapshot_meta.json` records the
   option-chain snapshot time.
3. If any input cannot be fetched after retries, or the chain has no two-sided quotes, the
   command stops with `RequiredDataError` (exit code 2). Relay the message and its fix. Do
   not forward-fill, substitute or continue.

### Phase 3: calibration and Gate B (before the test window is read)
1. `python <skill>/scripts/volarb_cli.py calibrate --config <cfg> --data-dir runs/<run_id>/raw --out runs/<run_id>`
   fits on train, evaluates on validation, never reads data on or after `test_start`, and
   writes `estimators.csv`, `n_trials.log`, `frozen_params.json`.
2. Present the evidence and state its limits: `val_rmse` is agreement with trailing realized
   vol (not a forecast test); `forecast_rmse_val` is the predictive error on validation.
3. **Wait** for Gate B approval (including the blend weights); record it with the hashes in
   `frozen_params.json`. Any change after this point must be reported as a sensitivity.

### Phase 4: screen, scenario replay, checks, report (after Gate B)
1. `python <skill>/scripts/volarb_cli.py run --config <cfg> --data-dir runs/<run_id>/raw --out runs/<run_id>`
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
   days, IV level, the top ticket) are chosen from the numbers.

## 4. Checks, edge cases and failure handling
- **No matches.** If no screened contract covers its estimated costs, the run still
  finishes (exit code 0) and prints, for example, "We checked 25 contracts and none
  covered the estimated costs, so there are no tickets and no scenario replay." Report
  that as the result. It is not an error.
- **Skipped checks.** A check that cannot run is reported as `SKIPPED` with its reason,
  never as `PASS`. With no tickets, R5-R8 are skipped as expected. `volarb check` on a
  run folder with a missing file (for example `scenario_daily.csv`) lists the skipped
  checks, prints "verification incomplete" and exits with code 2. Always tell the user
  how many checks passed, failed and were skipped.
- **Missing input.** Missing, empty, truncated or gappy inputs, a chain for another
  underlying, or a chain without two-sided quotes stop the run with exit code 2 and a
  message naming the file. Relay the fix: re-fetch, or point `--data-dir` at the folder
  that holds the files.
- **Repeated rows.** A contract listed twice in the option chain with identical quotes is
  screened once and reported with both CSV line numbers. If the quotes differ, the run
  stops and names both lines.
- **Time split.** Calibration input must end before `test_start` (asserted; tested).
- **No parametric leakage.** Numbers come only from code over hashed inputs; narrative may
  only cite files in the output directory.
- **Filters.** Quotes failing spread, open-interest, volume, quote-age, expiry, moneyness or
  out-of-the-money filters, or whose mid has no IV, are excluded and counted in
  `scan_facts.json`.
- **Wording.** Call the P&L a scenario replay; call the pricing and inversion results
  consistency checks; do not present them as predictive evidence or as proof of arbitrage.
  Label synthetic data as synthetic in every reply that uses it.

## 5. Safety and consent
- Ask before installing packages, before any network fetch (Gate A), and before writing
  outside the skill's `runs/` folder or a folder the user named.
- The tool sends no user data anywhere. A live fetch only requests public market data.
- Do not commit or share fetched market data. Check each provider's terms first.

## 6. Outputs (in the run's output folder)
`analytical_note.md`, `arb_report.xlsx`, `tickets.csv`, `screen_universe.csv`,
`cost_sensitivity.csv`, `scenario_daily.csv`, `per_ticket.csv`, `jump_days.csv`,
`checks.json`, `summary.json`, `data_manifest.json`, `frozen_params.json`, `estimators.csv`,
`n_trials.log`.

## 7. Attribution and limitations
Built for the HKUST Finance x AI WorkSwarm final project (openJiuwen/JiuwenSwarm). Source:
https://github.com/hans45867/spy-vol-screen (MIT). Limitations: Yahoo gives a delayed,
unsynchronised snapshot and no listing dates; IVs and marks are European-equivalent for
American options; fair vol is flat across strikes; IV is held constant at the snapshot
level; pricing uses a continuous dividend yield while the hedge receives the actual
discrete dividends.
