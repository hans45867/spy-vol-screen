---
name: btc-vol-arbitrage-scanner
description: A rigorous, time-split-aware volatility-arbitrage scanner for BTC options (Deribit). It fetches data, calibrates models, executes a gated arbitrage scan, and outputs an auditable trade-candidate report with a Cost Sensitivity Matrix.
---

# BTC Volatility Arbitrage Scanner

## 1. Scope
This skill provides a reusable financial procedure for a desk quant to identify BTC options where implied volatility (IV) diverges materially from model-fair volatility. It accounts for term structure, skew, liquidity, and tail risk. 

The procedure strictly enforces data lineage, prevents parametric (LLM) leakage, and requires two human-in-the-loop approval gates (Gate A: Pre-fetch, Gate B: Pre-freeze) to prevent look-ahead bias and peeking at test data.

## 2. Required Inputs & Dependencies
- **Environment:** `pandas`, `numpy`, `scipy`, `yfinance`, `requests`, `openpyxl`. 
- **Data Sources:** Deribit Public API (BTC Options), Yahoo Finance (BTC-USD Spot), FRED API (Risk-Free Rate).
- **Configuration (`config.yaml`):** 
  - Time-split boundaries (train/val/test/embargo).
  - Volatility estimators to test.
  - Pricing models to calibrate.
  - Transaction cost parameters (spreads, delta-hedge costs).
- **Approvals:** User must provide explicit text approvals for Gate A and Gate B.

## 3. Procedure (Workflow)

### Phase 1: Configuration & Gate A (Pre-Fetch)
1. Read the `config.yaml` and validate the required fields.
2. Generate the "End-to-End Plan" and the "Requirement-to-Artifact Matrix".
3. **WAIT** for the user's explicit Gate A approval. 
4. Bind the approval to the SHA-256 hash of `config.yaml`.

### Phase 2: Data Acquisition (Post-Gate A)
1. Fetch BTC spot history (`yfinance "BTC-USD"`) and BTC options data from Deribit (`get_instruments`, `get_book_summary_by_currency`).
2. Fetch Risk-Free rates (FRED).
3. Cache raw payloads to `runs/<run_id>/raw/` and record the SHA-256 fingerprints.
4. Record all fetches in `runs/<run_id>/data_fetch_log.jsonl`.
5. **FAIL** the run if historical data is unavailable; do not forward-fill silently.

### Phase 3: Model Calibration & Gate B (Pre-Freeze)
1. Fit volatility estimators (EWMA, GARCH, etc.) using **only** the TRAIN period (2020-2022).
2. Select the best model using **only** the VALIDATION period (2023-2024 H1). Increment `n_trials` for every candidate tested.
3. Compute fair values (Black-Scholes/Monte Carlo).
4. Present model evidence (estimators, choices, validation stats).
5. **WAIT** for the user's explicit Gate B approval. 
6. Bind the approval to the SHA-256 hash of the cached raw payloads. Freeze the baseline weights and seal the TEST window (2025-2026).

### Phase 4: Arbitrage Scan & Backtest (Post-Gate B)
1. Run the arbitrage scan on the TEST period only.
2. Apply transaction costs (two-regime spreads, delta-hedge costs, market impact).
3. Rank candidates: Gross IV-vs-Fair edge → Estimated Costs → **NET edge**. (Drop candidates where net edge <= 0).
4. Run the delta-hedge P&L backtest.
5. Generate the **Cost Sensitivity Matrix** (Official Frozen vs. Frictionless vs. Optimized Weekly) using cached data only. No new fetches allowed.

### Phase 5: Reporting & Review
1. Act as the "Reviewer": Independently recompute IV and fair vol from raw cached payloads.
2. Verify the time-split (no leakage), verify `n_trials`, and apply FDR/Deflated-Sharpe correction.
3. Generate `arb_report.xlsx` (including the Cost Sensitivity Matrix sheet and Decision-Node Data Lineage sheet).
4. Generate `analytical_note.md` with limitations and approval reproductions.

## 4. Checks & Failure Handling
- **Time-Split Integrity:** The agent MUST fail if any train parameter was informed by validation/test data, or if the test window is read before Gate B.
- **Data Integrity:** If Deribit API fails, retry with backoff. If still failing, mark SKIPPED with reason. Never fabricate data.
- **Parametric Leakage:** All numbers must be produced by deterministic code. The LLM may only write narrative based on cited evidence_refs.
- **Spread Filter:** Strikes whose quoted spread exceeds the configured % of mid must be marked SKIPPED (same as failed fetch), never silently included.

## 5. Outputs
- `runs/<run_id>/arb_report.xlsx` (Contains trade tickets, P&L, Cost Sensitivity, Data Lineage).
- `runs/<run_id>/analytical_note.md` (Narrative, limitations, reviewer summary).
- `runs/<run_id>/data_fetch_log.jsonl` (Evidence of all tool calls).
- `runs/<run_id>/raw/` (Cached payloads).

## 6. Attribution & Limitations
- **Attribution:** Built for the Finance with AI Agents course, utilizing the openJiuwen/WorkSwarm framework.
- **Limitations:** Deribit API history depth may not reach 2020-01-01. The user must verify the `data_start` logged in `data_fetch_log.jsonl`. Model-fair volatility is subject to estimator bias and crypto counterparty risk.