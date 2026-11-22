# Analytical Note — Vol-Arb Scanner & Backtest, run `volarb_20261118`

Prepared by: Report Synthesizer (report-synthesizer, t8-synthesis) · 2026-11-18/19
Assembled strictly from member artifacts under `runs/volarb_20261118/artifacts/` and run-level
records (`.json`, `.csv`, `.log`, `.md`). **No independent analysis; no invented numbers.**
Every quantitative statement traces to a deterministic script output over SHA-256-fingerprinted
cached payloads. Narratives are descriptive only.

Companion deliverable: `runs/volarb_20261118/arb_report.xlsx` (sheet inventory in §11).

> **HEADLINE HONESTY STATEMENT.** The BTC historical option backtest is a **PROJECTED P&L from a
> DECLARED synthetic-IV path** — no observed option-price history exists in the sealed dataset
> (single 2026-11-18 Deribit snapshot). Equity historical backtesting is **SKIPPED-with-reason**.
> The projected result is **negative net of costs** (net −28,443.46 USD across 25 tickets / 327
> portfolio days) and is reported as-is. The scan found **0 statistically significant divergences
> at 5% FDR** (BH q-min 0.607).

---

## 1. End-to-end procedure

| Stage | Node | Owner | Inputs | Outputs |
|---|---|---|---|---|
| 0. Gate A | N1 | t1 | config.yaml, universe.csv | `approvals/gate_a.json` (user "Approve", config SHA-256 `e5eaf888…`, 19:12:47+08:00) |
| 1. Fetch & cache | N2 | t2 | FRED/yfinance/Deribit public APIs | `raw/*` (134 payloads, per-call SHA-256), `data_fetch_log.jsonl` (237 entries = 236 initial + 1 probe re-log, all ok), `dataset.fingerprint=0902a616…` |
| 2. Vol-estimator evidence | N3 | t2 | cached spot + rates | `artifacts/vol_estimates.csv`, `n_trials.log` #0–35 |
| 3. Pricing-model evidence | N4 | t3 | vol_estimates.csv + cached spot + rates | `artifacts/model_fit.csv`, `gate_b_pricing_evidence.md`, `n_trials.log` #36–71 |
| 3b. Gate B approval + amendment | — | user | evidence summary | `approvals/gate_b.json` (verbatim approval 2026-11-18T22:20:37+08:00; amendment fair_vol_blend 50/50) |
| 4. Fair-vol freeze (test read #1) | N5 | t4 | cached payloads + gate_b.json weights | `artifacts/fair_vol_surface.csv`, `fair_vol_evidence.md`, `test_window_reads.log` (104 payloads) |
| 5. IV-vs-fair scan, FDR, ranking, tickets | N6 | t5 | fair surface + Deribit quotes + VIX | `artifacts/candidates.csv` (25), `tickets.csv` (25), `scan_facts.json`, `scan_narrative.md` |
| 6. Delta-hedge P&L, tail risk, stats | N7 | t6 | tickets + spot + rates | `artifacts/pnl_series.csv`, `pnl_daily_portfolio.csv`, `tail_risk.csv`, `backtest_report.md`, `jump_days.csv`, `backtest_skipped.log`, `liquidity_haircuts*.csv` |
| 7. Independent review | N8 | t7 | raw/ payloads only | `artifacts/reviewer_checks.md`, `reviewer_recompute.csv`, `reviewer_ds_recompute.csv`, `reviewer_reads.log`, updated `test_window_reads.log` |
| 8. Report assembly | — | t8 | all of the above | `arb_report.xlsx`, `analytical_note.md` |

Two-gate enforcement: no fetch before Gate A (2026-11-18T19:12:47+08:00; first fetch log row
19:18:48); no scan/backtest before Gate B (2026-11-18T22:20:37+08:00). Test window
(2025-01-01..2026-11-16) sealed at Gate B.

## 2. Estimator & model evidence (Gate B)

### 2.1 Realized-vol estimators (t2; `artifacts/vol_estimates.csv`)

6 candidates × 6 assets, window 21d annualized; fit on TRAIN (2020-01-01..2022-12-31), selected on
VALIDATION (2023-01-01..2024-06-30). Validation RMSE ranges across the 6 assets (vol units; from
`artifacts/vol_estimates.csv`):

| Estimator | params | train RMSE range | validation RMSE range |
|---|---|---|---|
| close_to_close | window 21 | 0.0000 | 0.0000 (identity baseline) |
| parkinson | window 21 | 0.0626–0.1085 | 0.0259–0.0543 |
| garman_klass | window 21 | 0.0632–0.1402 | 0.0266–0.0637 |
| yang_zhang | window 21, k=0.34 | 0.0193–0.1067 | 0.0133–0.0478 |
| **ewma (chosen primary)** | λ per asset on train (0.915–0.925) | 0.0171–0.0839 | **0.0090–0.0433** |
| garch(1,1) | ω/α/β/μ fitted on train | 0.0354–0.1826 | 0.0239–0.2107 (BTC-USD 0.2107) |

Per-asset EWMA λ (train-fitted): SPY 0.915 (val 0.0090), QQQ 0.915 (0.0124), AAPL 0.915 (0.0203),
MSFT 0.92 (0.0227), GLD 0.925 (0.0112), BTC-USD 0.92 (0.0433). EWMA has the lowest validation RMSE
on 5/6 assets; Yang-Zhang is best on MSFT (0.0190 vs EWMA 0.0227) and closest on BTC-USD
(0.0478 vs 0.0433). GARCH(1,1) overfits train clustering and does not transfer (BTC-USD 0.2107).

### 2.2 Pricing models (t3; `artifacts/model_fit.csv`, `gate_b_pricing_evidence.md`)

Calibrated on TRAIN only; selected on VALIDATION vs EWMA benchmark (`scope=primary`) and c2c 21d
(`scope=cross_check`). Primary validation RMSE ranges across the 6 assets + the pooled `ALL` row
(42 primary rows; `artifacts/model_fit.csv`):

| model | convention | val RMSE range (ewma benchmark) | status |
|---|---|---|---|
| **black_scholes (chosen)** | european | 1.46e-11 – 2.85e-11 (identity) | frozen BTC model |
| binomial | european | 1.02e-4 – 2.99e-4 | N=250 |
| binomial | american | 5.08e-3 – 1.57e-2 | diagnostic / frozen equity convention |
| trinomial | european | 9.35e-5 – 2.54e-4 | N=250 |
| trinomial | american | 4.97e-3 – 1.56e-2 | diagnostic / frozen equity convention |
| monte_carlo | european | 6.18e-4 – 1.57e-3 | paths=5000 (antithetic) |

Black-Scholes European is the frozen BTC pricing model (Deribit BTC options are European);
binomial/trinomial American remain the frozen convention for any equity (American) pricing. The
BS-European "identity" residuals (~1e-11) confirm the pricing engine returns the input vol.

### 2.3 Frozen fair-vol baseline (Gate B + amendment, t4)

`fair_vol = w_ewma·σ_ewma + w_yz·σ_yz`, with `w_ewma = w_yz = 0.5` (user decision, Gate B amendment,
2026-11-18, bound to dataset fingerprint `0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f`).

Per-asset blend at snapshot (valuation date = recorded data_end):

| asset | date | σ_ewma | σ_yz | fair_vol | spot |
|---|---|---|---|---|---|
| SPY | 2026-11-17 | 0.222749 | 0.174974 | 0.198861 | 732.44 |
| QQQ | 2026-11-17 | 0.340887 | 0.274533 | 0.307710 | 656.95 |
| AAPL | 2026-11-17 | 0.250835 | 0.293541 | 0.272188 | 351.91 |
| MSFT | 2026-11-17 | 0.348348 | 0.333264 | 0.340806 | 506.24 |
| GLD | 2026-11-17 | 0.258947 | 0.230717 | 0.244832 | 352.48 |
| BTC-USD | 2026-11-18 | 0.379133 | 0.376985 | 0.378059 | 64120.19 |

### 2.4 Reverse-vol check (inversion method stated)

- **Inversion method**: model-fair vol is recovered by inverting the model price. For the frozen
  **Black-Scholes (European)** model, the model price uses input vol = blended fair vol `0.378059`
  (BTC); IV is inverted from that price via standard BS-Vega Newton iteration. European identity ⇒
  model-fair IV ≡ input blended vol for every strike (verified per instrument, Δ < 1e-9).
- **Which model**: Black-Scholes European for BTC (frozen at Gate B). Equity surface SKIPped
  (0 active strikes) — no equity reverse check is possible; binomial/trinomial (American) are the
  frozen equity convention if a future live equity scan engages.
- **ATM vs delta-bucketed**: the BTC surface is evaluated **per strike** and then bucketed on |Δ|
  (Black 1973; buckets 0.00-0.10, 0.10-0.25, 0.25-0.50, 0.50-0.75, 0.75-0.90, 0.90-1.00). Bucket
  summary (t4 `fair_vol_evidence.md` §5): mean |fair−mark_iv| = 20.95 vol pts (0.00-0.10, n=8),
  3.71 (0.10-0.25, n=5), 5.86 (0.25-0.50, n=9), 3.66 (0.50-0.75, n=4). Inversion is per strike;
  buckets are attribution views of the same per-strike fair vol.
- MC cross-check: antithetic MC (5000 paths, seed 20261118); max |Δmc_iv − fair_vol| = 1.18 vol pts;
  1/26 NaN (MC price below BS no-arb bound). MC is diagnostic, not a value source.

## 3. Scan results (t5) and backtest results (t6)

### 3.1 Scan (test-window snapshot 2026-11-18)

- Universe 26 (BTC, after spread≤15%, OI≥500, vol≥100, age≤24h); regime **NORMAL** (VIX 23.74).
- Divergence z over the universe (μ=9.7526, sd=9.6936 vol pts, sample-sd); two-sided p; BH-FDR
  (m=26, α=0.05): **1 material divergence** (|z|≥2.0 and |divergence|≥3 vol pts), **0 significant at
  q≤0.05** (min q 0.607); **25 candidates** with positive net edge after costs; **1 dropped**
  (net ≤ 0: BTC-25DEC26-40000-P, −28.632 vol pts). None of the 25 cost-surviving candidates is
  flagged material; the single non-candidate is the material one that fails the net-edge test — the
  material divergence does not survive costs.
- Top-3 by z (rank 1–3): BTC-25DEC26-45000-P net 25.70 vol pts (z 1.861), BTC-29JAN27-40000-P
  net 26.05 (z 1.812), BTC-26MAR27-35000-P net 24.18 (z 1.587) — all `short_vol`. 25 tickets
  generated (1 contract each).

### 3.2 Backtest (t6) — PROJECTED, declared synthetic-IV path

- **Classification**: BTC historical option backtest = **PROJECTED P&L from a DECLARED synthetic-IV
  path** (synthetic IV = frozen logged mark_iv; entry = instrument creation date; no observed
  option history). Equity historical BT = **SKIPPED-with-reason** (`backtest_skipped.log`).
- **Window**: BTC tradable 2025-12-25..2026-11-16 (earliest Deribit listing..TEST_END); 25 tickets,
  327 portfolio days. All P&L rows carry `label=PROJECTED_synthetic_IV_declared_path`.
- **Cost model** (frozen block, no re-estimation): option leg fill = model_mid·(1 −/+ (fraction/2)·rel),
  round-trip = fraction·rel (convention (b), aligned with t5); sealed quote supplies only the
  relative spread width `rel=(ask−bid)/mid` — **no quote LEVEL is a P&L anchor**. Hedge 10 bps
  normal / 25 bps stress one-way charged per rebalance on |dH|·S; market impact power-law exp 0.6
  (zero below 5% ADV, base C0=10 bps, ×3 stress); commission $0.65/contract/side; stress = VIX≥25
  (causal) OR frozen cross-sectional spread percentile ≥90; ADV = trailing 21d mean BTC-USD dollar
  volume (causal).
- **Portfolio results (USD, size 1 contract/ticket)**:
  - GROSS P&L **−2,884.20** | NET P&L **−28,443.46**
  - hedge costs 5,767.88 | option-leg costs 131.28 | impact 0.00 | commission 32.50
  - Sharpe (ann, √252): GROSS **−0.234** | NET **−2.387**
  - Deflated-Sharpe (NET, N=72): p = **1.45e-13**, SR0 = 1.3429, SR_obs = −2.7194
  - VaR95 = 439.59, CVaR95 = 541.32, VaR99 = 529.13, CVaR99 = 771.26; maxDD NET −39,503.39
    (GROSS −19,189.84); skew 5.84, excess kurtosis 46.49
  - Jump-day overlay (diagnostic, P&L unchanged): 14 jump days; jump-day NET P&L sum 27,443.75
    (mean 1,960.27, worst 329.60); non-jump mean daily −86.98; **jump share of total NET P&L
    −96.5%** — i.e. losses are concentrated on jump/high-tail days.
- **Mid-flight correction (disclosed, decision node)**: v1 anchored option premium at the sealed
  2026-11-18 snapshot mid quote LEVEL while marking at entry-date model value → phantom BTC
  spot-drift P&L. v2 (FINAL) anchors entry/exit at MODEL value at each date; sealed quote supplies
  only relative spread width. Impact: v1 net **+112,171.00** / gross +133,895.00 (Sharpe 1.291 /
  1.536; deflated p 0.7446) → v2 net **−28,443.46** / gross −2,884.20 (Sharpe −2.387 / −0.234;
  deflated p 1.45e-13). **The correction made the result materially worse and was not selected by
  comparing multiple test-window variants**; no further variants were searched to flip the sign.
  Both anchor computations were compared only AFTER the phantom-drift mechanism was diagnosed
  (`backtest_report.md` §3b).
- **Negative result reported as-is.**
- **Residual limitation (flagged by reviewer, not a gate failure)**: the synthetic-IV path is a
  **constant** IV taken from the sealed 2026-11-18 snapshot, whose date is two days past TEST_END.
  It is a *declared evaluation input* (not a fitted parameter), the output is labelled PROJECTED,
  and no tuning used it — but the P&L must not be read as realized option returns.

### 3.3 Per-ticket NET P&L (USD; from `backtest_report.md` §4 / `tail_risk.csv` NET_T*)

T001 −2352.02 · T002 −13.48 · T003 −699.59 · T004 −2260.41 · T005 −36.26 · T006 −921.51 ·
T007 −3690.00 · T008 −934.52 · T009 −2530.01 · T010 −3733.97 · T011 +278.90 · T012 +351.15 ·
T013 −3284.36 · T014 +690.17 · T015 −3129.33 · T016 +91.26 · T017 −424.14 · T018 −4471.74 ·
T019 −134.43 · T020 −1159.06 · T021 +127.84 · T022 +179.02 · T023 −134.20 · T024 −413.47 ·
T025 +160.70. (All `short_vol`; hedge cost per ticket in backtest_report §4.)

## 4. SKIP disclosures (honest, logged)

1. **Equity option chains — live scan SKIPPED.** 22,765 strikes across 100 expiries
   (SPY/QQQ/AAPL/MSFT/GLD): 13,579 no two-sided bid/ask (`no_two_sided_quote_mid0`), 9,186 stale
   (`quote_age>24h` / `stale_and_*`), 990 spread-ok but stale ⇒ **0 active strikes**. Per-strike
   reasons in `artifacts/option_chains_skipped.csv` (22,765 strike rows; the reviewer's summary cites 22,766 scanned).
2. **Historical equity-option backtest — SKIPPED-with-reason.** Point-in-time snapshots only; no
   synthetic-IV path declared for equity at Gate B (`backtest.synthetic_iv_policy`).
3. **Deribit BTC option history — unavailable before 2025-12-25.** Public API expired probe
   returns only 62 recently-expired instruments (created 2026-11-14..15); earliest live creation
   2025-12-25 ⇒ **BTC historical BT is PROJECTED (declared synthetic-IV)**, not observed;
   tradable window 2025-12-25..2026-11-16. Live BTC scan viable (938 instruments; 731 spread≤15%;
   26 pass spread+liquidity).
4. **FX options — SKIPPED.** No historical FX option-chain source in the packages allowlist.
5. **Deribit IV fields** — `mark_iv` available for all 938; no `bid_iv/ask_iv`. Scan IV = mark_iv;
   spread filters evaluated on bid/ask **prices**.

## 5. Limitation disclosures

- **Estimator bias**: EWMA/Yang-Zhang are model-based smooths; EWMA λ (0.915–0.925) fitted on train
  may not reflect post-2024 regimes; GARCH(1,1) excluded (BTC OOS 0.2107). Cross-check only.
- **Stale quotes**: equity chains captured while US market closed (~2026-11-18 06:30 ET); 9,186
  strikes older than 24h excluded; single point-in-time snapshot, no intraday refresh.
- **Liquidity / haircuts**: BTC candidates pass OI≥500/vol≥100 at snapshot; depth beyond top-of-book
  is not modeled; power-law impact exponent 0.6 with 5% ADV zero-impact band; two-regime spread
  fractions parameterized (btc 0.03 normal / 0.08 stress). Impact realized 0.00 in P&L because
  size 1 contract ≪ 5% ADV floor.
- **Jump / tail risk**: daily delta hedge leaves gap risk between rebalances; short-vol tickets are
  exposed to jump-to-default moves. Empirically 14 jump days drive **−96.5%** of total NET P&L
  (diagnostic overlay) — the projected loss is a tail-day phenomenon, not a steady decay.
- **Crypto counterparty risk**: Deribit venue/counterparty, collateral and settlement risk are not
  priced into the P&L; BTC spot assumption (yfinance close) may differ from Deribit MTM.
- **Projected-P&L limitation**: the BTC backtest uses a declared synthetic-IV path (frozen mark_iv
  held constant, only relative spread width from the sealed snapshot). It is **not observed
  option-price history** and must not be read as realized P&L. The pure model-value anchoring (v2)
  removes spot-drift artifacts but also removes any real quote-path variation. The synthetic-IV
  input is dated 2026-11-18 — **two days after TEST_END** — and is a declared, untuned evaluation
  input (reviewer-flagged limitation).
- **Liquidity haircut realization**: with size 1 contract, impact is 0.00 USD on every ticket
  (power-law term zero below the 5% ADV band; `liquidity_haircuts_per_ticket.csv`,
  `liquidity_haircuts.csv`). Haircuts therefore do not bind at this size — a scale-up would.
- **Residual parametric-leakage risk**: evaluation/material dates (chain snapshots 2026-11-17/18,
  test window 2025-01-01..2026-11-16) fall **after** the knowledge cutoff of mainstream LLM
  front-ends (typically ≤ late-2024 / early-2025). Numbers come from deterministic code over
  cached, SHA-256-fingerprinted payloads; no parameter derives from any LLM's memory and narrative
  cannot change a statistic. Residual risk is **low but non-zero**: an LLM with a mid/late-2025
  cutoff could possess prior knowledge of 2025-26 realized paths, and LLM-authored narrative could
  in principle reflect retrospection. Mitigations: two-gate approval, cached-raw-only computation,
  script-prefix-bound n_trials, independent reviewer recompute.
- **Rate approximation**: US FRED DGS3MO/DGS1 used as model input for all assets incl. BTC
  (documented Gate B convention); BTC rates differ in practice. **Dividends ignored** (documented).

### 5b. Adopted audit disclosures (5) — reviewer-recorded, adopted by the Lead

1. **Constant synthetic IV** comes from the sealed 2026-11-18 snapshot (**2 days past TEST_END**);
   declared input, PROJECTED label, **not realized option history**, no tuning used it.
2. The **pre-fix (v1) backtest read lines were superseded** rather than preserved as a third log
   event (payload-identical, no extra peeking; disclosed in `t6-scratch` description and §3b).
3. **Historical read-log schema non-uniform for t4/t5**; canonical from t6 onward (append-only,
   nothing truncated, baseline 5/5 preserved byte-identical).
4. **mark_iv vs bid/ask-mid IV differ 0.02–1.53 vol pts** (mark is smoothed; the scan correctly uses
   mark_iv per Gate B).
5. **Equity option backtest SKIPPED-with-reason** (0 of 22,766 usable strikes; no synthetic
   substitution per policy).

## 6. Decision-node data-lineage report (EVERY node)

Format per node: (1) name/objective, (2) permitted date boundary, (3) exact data sources/endpoints
from `data_fetch_log.jsonl`, (4) filtering/preprocessing rules, (5) prohibited inputs explicitly
blocked, (6) execution script → output artifact mapping.

### N1 — Gate A: universe & config binding
1. Define universe, source mapping, scan/backtest config; bind config.yaml SHA-256.
2. 2020-01-01..data_end (no fetch yet).
3. None (authoring only, no network — no fetch-log rows for N1).
4. FX marked skipped; source mapping per asset (yfinance spot+chains; Deribit public for BTC; FRED
   `fredgraph.csv` rates; yfinance ^VIX).
5. Any fetch before approval timestamp 2026-11-18T19:12:47+08:00 (enforced: first fetch row 19:18:48).
6. Authoring (t1-gate-a-package) → `config.yaml`, `universe.csv`, `approvals/gate_a.json`
   (config SHA-256 `e5eaf8885b7243ef0b506f6ea629c2dd9f6ce65c69734547e7c310bbd9397782`).

### N2 — Phase A data acquisition
1. Fetch all spot/chain/rate data; cache raw payloads with SHA-256; log per call.
2. 2020-01-01..2026-11-18 (actual data_end per series; `per_series_data_end.json`).
3. Endpoints (236 rows, all status ok): `https://fred.stlouisfed.org/graph/fredgraph.csv`
   (id=DGS3MO, DGS1; cosd=2020-01-01); `yfinance://Ticker.history` (7 spot series);
   `yfinance://Ticker.option_chain` (100 calls, expiries 2026-11-18..2028-12-15 across
   SPY/QQQ/AAPL/MSFT/GLD); `https://www.deribit.com/api/v2/public/get_book_summary_by_currency`
   (BTC, option); `.../get_instruments` (expired=false/true, count=1000/100);
   `.../get_order_book` (20 instruments); 101 local filter/summary/fingerprint rows.
4. quote_age_max_hours=24; spread filter equity≤10% mid, BTC≤15%; OI≥500, vol≥100; rate
   interpolation `linear_between_quoted_dates`.
5. No unlogged call; no live refetch post-cache; FX chains (no allowlisted source) blocked.
6. `fetch_phase_a.py`, `fetch_deribit_phase_a.py` → `raw/*` (134 payloads),
   `data_fetch_log.jsonl`, `dataset.fingerprint=0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f`,
   `per_series_data_end.json`, `artifacts/option_chains_{filtered,skipped}.csv`,
   `artifacts/deribit_quote_profile.csv`.

### N3 — Vol-estimator selection (Gate B evidence)
1. Fit 6 realized-vol estimators on TRAIN, select by validation OOS RMSE.
2. Fit ≤ 2022-12-31; select 2023-01-01..2024-06-30; embargo (2024-07-01..2024-12-31) excluded.
3. Cached raw spot payloads (`yf_spot_*.csv`) + FRED rates only (rows in data_fetch_log.jsonl).
4. Window 21d annualized; EWMA λ per asset on train (SPY 0.915, QQQ 0.915, AAPL 0.915, MSFT 0.92,
   GLD 0.925, BTC-USD 0.92); GARCH/EWMA params train-only; per-asset validation RMSE.
5. Test-window data blocked (assert `index < TEST_START`); no divergence scan; no test reads.
6. `vol_estimators.py` → `artifacts/vol_estimates.csv`, `n_trials.log` (trials 0–35).

### N4 — Pricing-model selection (Gate B evidence)
1. Calibrate BS/binomial/trinomial/MC on TRAIN; select on VALIDATION.
2. Calibration ≤ 2022-12-31; selection 2023-01-01..2024-06-30; spot truncated at 2024-06-30.
3. `artifacts/vol_estimates.csv` (EWMA λ), cached spot raw payloads, FRED rates; contract grid:
   first trading day each month, moneyness 0.95/1.00/1.05 × TTM 30/90/180 d × call/put.
4. Benchmark = EWMA (primary) / c2c 21d (cross-check); RMSE/MAE in vol units; MC antithetic seed
   20261118; dividends ignored (documented).
5. Chain payloads (2026 snapshots) NEVER opened in calibration; no test-window reads; embargo absent
   (asserted in `calibrate_pricing_models.py`).
6. `calibrate_pricing_models.py`, `pricing_models.py`, `probe_vol_consistency.py` →
   `artifacts/model_fit.csv`, `gate_b_pricing_evidence.md`, `n_trials.log` (trials 36–71; driver
   sha256 `ce6b64cccb4b…`).

### N5 — Fair-vol surface freeze (test-window read #1)
1. Produce model-fair vol per strike + delta buckets on frozen baseline
   (0.5·EWMA + 0.5·YZ; Black-Scholes European for BTC).
2. Evaluation window 2025-01-01..2026-11-16 (sealed at Gate B; read exactly once, logged).
3. Cached spot + chain payloads per data_fetch_log.jsonl; FRED rates; `approvals/gate_b.json`
   (blend weights). 104 payloads logged in `test_window_reads.log` (event t4, 23:01:55+08:00).
4. fair_vol = w_ewma·σ_ewma + w_yz·σ_yz (0.5/0.5); surface_type strike_surface (26) +
   asset_benchmark (6); delta buckets on |Δ| (Black 1973); r = DGS3MO (T≤90d)/DGS1 (T≥365d)/linear
   blend; ttm = (expiry − valuation_date).days/365; MC cross-check 5000 paths seed 20261118.
5. No estimator/model re-tuning; no second read; no n_trials appends (evaluation-only).
6. `fair_vol_surface.py` (sha256 `e384312f6237a956…`) → `artifacts/fair_vol_surface.csv`
   (sha256 75a1d649… verified by reviewer), `fair_vol_evidence.md`, `test_window_reads.log`.

### N6 — IV-vs-fair scan, FDR, ranking, tickets
1. Compare mark_iv vs fair vol; BH-FDR q; rule-based threshold ranking; net-edge tickets after costs.
2. Test window only (sealed 2025-01-01..2026-11-16; scan read_id=2 at 23:27:21+08:00).
3. `fair_vol_surface.csv` + Deribit book-summary/instruments raw payloads (mark_iv, bid/ask, OI,
   volume; sha256 in scan_facts.json) + `yf_spot_vix_VIX.csv` (regime).
4. z_threshold 2.0; min_abs_divergence 3.0 vol pts; spread ≤15% BTC; OI≥500, vol≥100; costs:
   two-regime effective spread (btc normal 0.03/stress 0.08; regime NORMAL, VIX 23.74<25),
   power-law impact (exponent 0.6), commission 0.65/contract; net edge = gross − cost;
   `dropped_net_le_zero` removed (1).
5. No synthetic data; skipped strikes never silently included; no analysis outside logged rows.
6. `scan_iv_fair.py` / `scan_rank_tickets.py` (t5; surface sha256 `75a1d649…`) →
   `artifacts/candidates.csv` (25), `tickets.csv` (25), `scan_facts.json`, `scan_narrative.md`,
   `approvals/gate_b.json` (written by t5; binds dataset fingerprint 0902a616…).

### N7 — Delta-hedge P&L backtest + tail risk + stats
1. Simulate delta-hedged P&L with per-rebalance costs; tail risk; liquidity haircuts; Deflated
   Sharpe; **PROJECTED from a declared synthetic-IV path**.
2. BTC tradable window 2025-12-25..2026-11-16 (earliest Deribit listing..TEST_END); equity
   historical BT SKIPPED-with-reason.
3. `artifacts/tickets.csv`, BTC spot raw (`yf_spot_BTC_USD.csv`), ^VIX raw (`yf_spot_vix_VIX.csv`),
   FRED `fred_DGS3MO.csv`/`fred_DGS1.csv`, Deribit book summary/instruments/quote profile.
4. Synthetic IV = frozen logged mark_iv; entry = instrument creation date; option-leg fill =
   model_mid·(1 −/+ (fraction/2)·rel), round-trip = fraction·rel; hedge 10/25 bps one-way per
   rebalance on |dH|·S; power-law impact exp 0.6 (0 below 5% ADV); commission $0.65/contract/side;
   regime VIX≥25 OR frozen spread pctile≥90; ADV = trailing 21d mean BTC-USD dollar volume (causal);
   daily hedge.
5. No observed option history fabricated as real (all rows label
   `PROJECTED_synthetic_IV_declared_path`); no synthetic-IV for equity (SKIPPED); no frozen
   parameter re-estimation; no look-ahead; no variant search on test P&L.
6. `backtest_engine.py` (t6) → `artifacts/pnl_series.csv` (3,866 rows),
   `pnl_daily_portfolio.csv` (327 days), `tail_risk.csv` (portfolio + 25 per-ticket),
   `backtest_report.md`, `jump_days.csv`, `backtest_skipped.log`, `liquidity_haircuts.csv`, `liquidity_haircuts_per_ticket.csv`. Read events: two canonical t6
   events (t6-scratch, t6-official) in cumulative `test_window_reads.log`, payload set identical.

### N7b — Backtest anchor correction (mid-flight decision node, before/after)
1. Objective: correct the option-leg P&L anchor so P&L reflects a tradeable strategy (no phantom
   spot-drift); document the correction with before/after numbers.
2. Permitted boundary: same sealed BTC window 2025-12-25..2026-11-16; no new payloads.
3. Exact sources: identical payload set (7) as N7; both passes logged in `test_window_reads.log`
   as `t6-scratch` (2026-11-18T23:29:35+08:00) and `t6-official` (2026-11-19T00:18:51+08:00),
   7/7 hashes re-verified on disk, payload sets identical.
4. Change: v1 anchored premium at the sealed snapshot mid quote LEVEL (phantom spot-drift between
   entry date and 2026-11-18 snapshot date); v2 anchors entry/exit at MODEL value at each date and
   uses the sealed quote only for relative spread width `rel=(ask−bid)/mid`.
5. Prohibited: no frozen parameter change (config `e5eaf888…`, Gate B untouched, n_trials=72); no
   variant search on test P&L; no new peeking (payload set identical, fetch log 237 rows).
6. Execution/artifacts: `backtest_engine.py` → `backtest_report.md` §3b + §7; `pnl_series.csv`
   (3,866 rows), `pnl_daily_portfolio.csv` (327), `tail_risk.csv` (27) — one artifact set only.
   **BEFORE (v1)**: net +112,171.00 | gross +133,895.00 | net Sharpe 1.291 | gross Sharpe 1.536 |
   deflated p 0.7446 | SR0 1.1559 | VaR95 424.27 | CVaR95 523.54 | VaR99 513.02 | CVaR99 746.82 |
   maxDD −19,778.16. **AFTER (v2)**: net −28,443.46 | gross −2,884.20 | net Sharpe −2.387 |
   gross Sharpe −0.234 | deflated p 1.45e-13 | VaR95 439.59 | CVaR95 541.32 | maxDD −39,503.39.
   Reviewer adjudication: **PASS — disclosed mechanical fix, not a single-read violation**;
   per-ticket snapshot-LEVEL-minus-model anchor sums to **−138,554 USD** vs reported v1→v2 swing of
   **+140,614 USD** (same sign, within ~1.5%), i.e. the swing is fully explained mechanically.

### N8 — Independent review
1. Recompute IV/fair/P&L from cached raw only; audit time-split, test-read-once, n_trials,
   FDR/Deflated-Sharpe, lineage, approvals, backtest-correction adjudication.
2. All windows; recompute from `raw/` payloads only.
3. `raw/*` cached payloads + `data_fetch_log.jsonl` + fingerprints (never upstream intermediates).
4. Time-split asserts (reviewer_timesplit_check.py: 0 embargo/0 test rows in fit/select masks);
   n_trials honesty (72/72 hashes); FDR (BH exact) + Deflated-Sharpe recomputation; min/max date
   cross-checks; SKIPPED-list row counts; read events logged with hashes.
5. No upstream intermediate as input; nothing beyond cached payloads.
6. `reviewer_hash_check.py`, `reviewer_ntrials_check.py`, `reviewer_ntrials_refit.py`,
   `reviewer_log_coverage.py`, `reviewer_append_reads.py`, `reviewer_timesplit_check.py`,
   `reviewer_fdr_check.py`, `reviewer_ds_check.py`, `reviewer_recompute.py`, `reviewer_t6_events_check.py`, `reviewer_t6_final_check.py` (t7) → `artifacts/reviewer_checks.md`,
   `reviewer_recompute.csv`, `reviewer_reads.log`, updated `test_window_reads.log`.

## 7. Requirement-to-artifact matrix

| Requirement | Evidence artifact(s) | Where in report |
|---|---|---|
| Data fetched/cached, SHA-256 logged | `raw/*` 134; `data_fetch_log.jsonl` 236 ok | xlsx summary; lineage N2 |
| Per-asset dates inside 2020-01-01..data_end | `per_series_data_end.json` | xlsx summary |
| Vol estimators train-fit / val-select | `vol_estimates.csv`; `n_trials.log` 0–35 | xlsx summary; lineage N3 |
| Pricing models train-calib / val-select | `model_fit.csv`; `n_trials.log` 36–71 | xlsx summary; lineage N4 |
| Gate A before any fetch | `approvals/gate_a.json` (19:12:47+08:00) | xlsx approvals |
| Gate B seals test window + amendment | `approvals/gate_b.json` (22:20:37+08:00) | xlsx approvals |
| IV-vs-fair per strike, z & FDR q | `fair_vol_surface.csv`, `candidates.csv` | xlsx iv_vs_realized |
| Ranked candidates w/ NET edge | `candidates.csv`, `scan_facts.json` | xlsx candidates |
| Tickets from thresholds | `tickets.csv` | xlsx tickets |
| Delta-hedged P&L GROSS+NET | `pnl_series.csv`, `pnl_daily_portfolio.csv`, `backtest_report.md` | xlsx pnl |
| Tail risk + liquidity haircuts | `tail_risk.csv` (portfolio + 25 per-ticket); `liquidity_haircuts_per_ticket.csv` | xlsx tail_risk |
| FDR + Deflated-Sharpe + n_trials | `tail_risk.csv` (portfolio stats), `scan_facts.json`, `n_trials.log` | xlsx stats |
| Decision-node lineage every node | §6 of this note | xlsx decision_node_lineage |
| Approvals verbatim + fingerprints | `gate_a.json`, `gate_b.json` | xlsx approvals; §9 |
| Reviewer checks mapped script→sheet/cell | `reviewer_checks.md`, `reviewer_recompute.csv` | xlsx reviewer_check |
| PROJECTED/synthetic-IV + negative result disclosed | `backtest_report.md` §0/§3b; P&L labels | xlsx summary/pnl; lineage N7 |

## 8. n_trials & corrections

- **n_trials_total = 72** validation evaluations (trial_index 0–71): 36 vol-estimator trials
  (6 estimators × 6 assets) + 36 pricing-model trials (4 models × 6 assets European +
  binomial/trinomial American × 6 = 24+12). Ledger `runs/volarb_20261118/n_trials.log`
  (73 lines incl. `n_trials_total=72`).
- **Reviewer-verified**: all 72 lines are `validation_evaluation`; none references a date ≥
  2025-01-01; config_sha256 prefixes recomputed and matched for all 72 lines.
- **FDR correction**: Benjamini-Hochberg, α = 0.05, over the 26-instrument universe (m=26);
  p = 2(1−Φ(|z|)), q = monotone min over j≥i (p_j·m/j). Result: min q 0.607 ⇒ **0 significant at
  5% FDR**; 1 material divergence (|z|≥2.0 & ≥3 vol pts). Thresholds frozen at Gate B, not
  re-tuned in-test.
- **Deflated-Sharpe correction**: applied to NET backtest Sharpe for N=72 trial multiplicity:
  SR0 = 1.3429, SR_obs = −2.7194, deflated p = 1.45e-13 (GROSS row: SR0 0.2474, SR_obs −0.2671,
  p 2.61e-07). The observed strategy does not beat the trial-deflated null.
- **Backtest correction (decision node, disclosed)**: v1→v2 anchor fix (see §3.2); correction made
  the result worse and was not variant-shopped; both scratch and official passes reconcile to
  0.00 difference.

## 9. Approvals (reproduced verbatim)

### Gate A (user verbatim; `approvals/gate_a.json`)
> **"Approve"**

- config_sha256: `e5eaf8885b7243ef0b506f6ea629c2dd9f6ce65c69734547e7c310bbd9397782`
- approved_at: `2026-11-18T19:12:47+08:00`
- binding: `no data outside 2020-01-01..data_end`

### Gate B (user verbatim; `approvals/gate_b.json`)
> **"I approve Gate B. I authorize the freeze of the EWMA (primary) and Yang-Zhang (secondary) baseline weights, the specified pricing models (Black-Scholes for BTC, binomial/trinomial for equity), and the cost parameters exactly as presented. I acknowledge the universe constraints, including the SKIPPED status for equity and FX, and the limited Deribit backtest window. I seal the test window (2025-01-01 to 2026-11-16) and authorize the scan and backtest phase to proceed."**

- dataset_sha256: `0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f`
- approved_at: `2026-11-18T22:20:37+08:00`

### Gate B amendment (user decision verbatim; `gate_b.json` → `gate_b_amendments[0]`)
- item: `fair_vol_blend`
- value: `{"w_ewma": 0.5, "w_yz": 0.5}`
- user_verbatim_choice: `"50/50 equal-weight"`
- decided_at: `2026-11-18`
- binding: dataset fingerprint `0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f`
  (relayed by team-leader 2026-11-18 22:43:27 +08:00; recorded in gate_b.json by t5; resolved by
  the t4 driver as w_source=gate_b.json with weights 0.5/0.5 — reviewer lineage-confirmed).

## 10. Reviewer check summary — FINAL (all checks adjudicated)

Source: `artifacts/reviewer_checks.md` (final, all checks adjudicated), `reviewer_recompute.csv`,
`reviewer_ds_recompute.csv`, `reviewer_reads.log`. Sheet: `reviewer_check`.

| Check | Verdict | Evidence refs |
|---|---|---|
| C1 IV / fair-vol + P&L (frozen baseline) | **PASS** | `reviewer_recompute.csv` (98 evidence rows): 6 frozen vol recomputes Δ<1e-9; 26/26 model prices Δ<1e-12; mid-IV vs mark_iv 0.02–1.53 vol pts; P&L entry values ≤2.4e-4 and sums exact |
| C2 time-split enforcement | **PASS** | script audit (`vol_estimators.py`, `calibrate_pricing_models.py`) + `reviewer_timesplit_check.py`: 0 embargo / 0 test rows in every fit+select mask |
| C3 test-window read discipline | **PASS** | `test_window_reads.log` (8 non-comment lines: 5 pre-t6 baseline + 2 t6 + 1 reviewer audit): 4 pipeline reads + reviewer reads, all hash-logged; `t6-scratch`≡`t6-official` payload set 7/7; pre-t6 baseline 5/5 preserved byte-identical (`reviewer_reads_preserve_check.py`) |
| C4 n_trials accounting = 72 | **PASS** | `n_trials.log` 73 lines, 72/72 config hashes recomputed; no test-period trials |
| C5 BH-FDR + Deflated-Sharpe | **PASS** | BH q exact (max |Δ| 0.0, min q 0.607, 0 sig at q≤0.05); Deflated-Sharpe reproduced to **4.4e-16** (`reviewer_ds_recompute.csv`: p 1.45e-13, SR0 1.3429, SR_obs −2.7194, N=72) |
| C6 data integrity | **PASS** (gap re-logged & closed) | `dataset.fingerprint` 0902a616… exact; probe payload re-logged and hash-MATCH; per-series ranges exact; SKIPPED lists exact; fetch log 237 rows |
| C7 decision-node lineage | **PASS** t2/t3/t4/t5/t6 | `scan_facts.json` surface sha 75a1d649… MATCH; divergence reproduced 8e-15; engine↔outputs trace (`reviewer_t6_events_check.py`, `reviewer_t6_final_check.py`) |
| C8 approvals | **PASS** | `gate_a.json` config sha e5eaf888… recomputed MATCH; `gate_b.json` dataset sha 0902a616… MATCH; amendment 0.5/0.5 verbatim |
| **Backtest correction (mid-flight fix)** | **PASS — disclosed mechanical fix, NOT a single-read violation** | per-ticket snapshot-LEVEL-minus-model anchor sums **−138,554 USD** vs reported v1→v2 swing **+140,614 USD** (same sign, ~1.5% residual = rounded r); 1 logging note (non-blocking) |
| Flagged limitation | **FLAGGED (not a failure)** | constant synthetic IV from the 2026-11-18 snapshot (2 days past TEST_END) — declared PROJECTED input, no tuning |

Overall reviewer conclusion: **every check passes**; two blocking engine defects were found by the
audit and fixed before the official pass; the final result is a **negative (no tradable edge)
outcome reported as-is**.

### 10b. Test-window read ledger (disclose read count + adjudication)

Pipeline evaluation reads = **4**, all logged with payload hashes in the cumulative
`test_window_reads.log` (8 non-comment lines = 5 pre-t6 baseline + t6-scratch + t6-official + 1 reviewer audit event):

| # | Event | Timestamp (+08:00) | Scope / payloads |
|---|---|---|---|
| 1 | t4 `test_window_read` | 2026-11-18T23:01:55 | first authorized evaluation read; 104 payloads with on-disk + log sha256 |
| 2 | t5 scan (`read_id=2`) | 2026-11-18T23:27:21 | 26 instruments; payload_sha256 {book 88a0e56b…, instruments eda221b8…, VIX 3bbdf824…}; surface_sha256 75a1d649… |
| 3 | t6-scratch | 2026-11-18T23:29:35 | 7 payloads, canonical schema, 25/25 tickets; discloses v1 read-line supersession |
| 4 | t6-official | 2026-11-19T00:18:51 | identical 7-payload set (basename+sha256 tuples equal); window 2025-12-25..2026-11-16 |
| — | reviewer reads | pre-t6 & 2026-11-19T01:02:29 | verification reads (not evaluation budget), hashed; `reviewer_reads.log` |

Cumulative-log integrity: the 5 pre-t6 baseline lines are preserved **byte-identical** (0 missing),
the two t6 canonical events appended after them, no truncation, no key-based filtering
(`reviewer_reads_preservation_check.py`). `data_fetch_log.jsonl` remained **237 rows** throughout
(no re-fetch of the sealed snapshot). **Adjudication: PASS** (scratch = disclosed mechanical-fix
validation, not a second peek at new data).

### 10c. Non-blocking discrepancies (verbatim, as the reviewer recorded them)

1. **RESOLVED** — `raw/deribit_get_instruments_BTC_option_true_1000.json` had no fetch-log hash row;
   re-logged on request, hash matches on disk, fingerprint unchanged (0902a616…). Closed.
2. **OBSERVED (non-blocking)** — `test_window_reads.log` historical schema non-uniform (t4
   `payloads` list, t5 `payload_sha256` dict + `read_id`), t6 canonical. Cumulative append-only
   policy now enforced; all prior lines preserved verbatim.
3. **OBSERVED (non-blocking)** — Deribit `mark_iv` vs bid/ask-mid IV differ by **0.02–1.53 vol pts**
   (mark is smoothed; scan correctly uses mark_iv per Gate B).
4. **OBSERVED (non-blocking)** — the pre-fix (v1) backtest read lines were **superseded** rather than
   preserved as a third event; disclosed in the `t6-scratch` description and report §3b, corroborated
   by the reviewer's independent drift-term recompute (−138.5k vs +140.6k). Logging imperfection, not
   a leak (payload set identical, no frozen parameter moved, fix adverse).
5. **FLAGGED (limitation, not a failure)** — **constant synthetic IV** sourced from the sealed
   snapshot dated 2026-11-18, **two days past TEST_END**; declared evaluation input, PROJECTED label,
   no tuning used it. P&L is not realized option history. Equity historical BT is
   **SKIPPED-with-reason** (0 of 22,766 strikes usable; no synthetic substitution per policy).

### 10d. LLM model versions & parametric-leakage disclosure

- Reviewer recorded its runtime LLM in `reviewer_reads.log`: **deepseek-v4-flash-0731**. This report's
  assembler (report-synthesizer) runs the same family: **deepseek-v4-flash-0731**. Every agent's
  model/version should be recorded in the final run log for full transparency; numbers are produced
  by deterministic code, so model identity cannot change a statistic.
- **Run-log facts recorded with this report**: dataset fingerprint
  `0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f`; config sha256
  `e5eaf8885b7243ef0b506f6ea629c2dd9f6ce65c69734547e7c310bbd9397782`; `fair_vol_surface.csv` sha256
  `75a1d6499251714e…`; reviewer LLM **deepseek-v4-flash-0731**; assembler LLM
  **deepseek-v4-flash-0731**; n_trials 72; fetch log 237 rows; `reviewer_recompute.csv` 98 evidence
  rows. (Machine-readable copy: `runs/volarb_20261118/report_manifest.json`.)
- **Residual parametric-leakage risk, stated explicitly**: the evaluation material (chain/Deribit
  snapshots 2026-11-17/18; test window 2025-01-01..2026-11-16) lies **after** the plausible training
  cutoff of mainstream LLM front-ends (typically ≤ late-2024 / early-2025). Residual risk is
  **low but non-zero**: a model with a mid/late-2025 cutoff could hold prior knowledge of realized
  2025–26 paths (not used as any parameter input — all parameters are fitted on train/validation
  from cached raw data), and LLM-authored narrative could in principle reflect retrospection
  (narrative cannot alter any computed statistic). Mitigations: two-gate approval, cached-raw-only
  computation, script-prefix-bounded n_trials, independent reviewer recompute.

## 11. Sheet inventory (arb_report.xlsx)

summary · iv_vs_realized · candidates · tickets · pnl · tail_risk · stats ·
decision_node_lineage · approvals · requirement_matrix · reviewer_check

---

*End of analytical note. All paths relative to `C:/Users/DELL/Documents/IEDA 4000H/Project Folder`.*

---

## 12. Supplementary Sensitivity Run (user-requested 2026-11-19; NOT part of the frozen Gate B experiment)

This section integrates the Supplementary Sensitivity Run into the report package **without altering the official baseline** (sections 1–11 above and the 11 official sheets of `arb_report.xlsx` remain byte-identical; the official run was **not** re-run or recomputed). It is assembled strictly from the supplementary member artifacts; all numbers below cite their source artifact.

### 12.1 User scope (verbatim, as recorded in the task dispatch 2026-11-19)

> "I want to run a supplementary sensitivity analysis to address two limitations in the current Gate B run. Keep the original Gate B baseline intact and do not alter the official net-negative BTC results…" — numbered instructions 1–4 recorded by the Lead at dispatch: (1) relaxed last-close quote-age acceptance; (2) 15%/25% spread filters; (3) expanded mid-cap + commodity-proxy universe; (4) Gross vs Net edge after the frozen cost haircut.

### 12.2 Configuration, fingerprints & quarantine anchors

| item | value |
|---|---|
| `config_supp.yaml` path | `C:/Users/DELL/Documents/IEDA 4000H/Project Folder/config_supp.yaml` |
| `config_supp.yaml` SHA-256 | `7c85bab8692f08fc5eff7977edfe153328de27e32c60875143773d8ca119da28` (verified locally) |
| official `config.yaml` SHA-256 (unchanged) | `e5eaf8885b7243ef0b506f6ea629c2dd9f6ce65c69734547e7c310bbd9397782` |
| supplementary dataset fingerprint | `b8ea2702bf4222315e4f8d2fa85cee4e26d5754c9c1d14451ced9253bac51ce6` — SHA-256 over sorted concat of the 162 new payload hashes in `raw_supp/` (file `runs/volarb_20261118/supp_dataset.fingerprint`) |
| official dataset fingerprint (unchanged) | `0902a616695381f3a7c3aeec938889e6fa9b31f33272af368f0f14690bea2a4f` |
| official n_trials.log (unchanged, SHA-256) | `9c3e19da8845dd97f06a7546d49c90e1a7ca54cd0723c0efc979b3721aaf7348` (72 official trials; no supplementary trials appended) |

Sanctioned relaxations — live **only** in `config_supp.yaml` (official `config.yaml` byte-identical, per `supp_baseline_snapshot.json` quarantine):
- `quote_age_max_hours: 72` — last-close acceptance (official 24h); actual quote timestamps logged
- `spread_filter.max_spread_pct_of_mid: { index_etf: 0.15, single_stock: 0.25, btc: 0.15 }` (official equity 0.10 / btc 0.15); commodity_etf fallback 0.15
- universe additions: **RBLX** (single_stock, market cap USD 33.9B verified via yfinance Ticker.info 2026-11-19, 17 expiries — the only mid-cap candidate verified within $10–50B; SQ unverifiable, DASH/HOOD >50B, DKNG/SNAP/TTD <10B, all documented in `supp_ticker_verification.json`), **USO / SLV / UNG** (commodity_etf proxies, option activity verified — 22/22/12 expiries; `supp_selected_tickers.csv`)
- transaction-cost block **UNCHANGED** (frozen Gate A values); all other parameters (time split, scan thresholds z≥2.0 / |Δ|≥3.0 vol pts / OI≥500 / vol≥100, vix_threshold 25, spread_pctile_threshold 90, commission 0.65) identical to official

### 12.3 Supplementary fair-vol levels (frozen baseline, no re-calibration)

Supplementary per-asset fair-vol values use the frozen 50/50 EWMA/Yang-Zhang blend (gate_b.json Gate B amendment), frozen estimator module `scripts/vol_estimators.py` (YZ window=21, k=0.34), and the frozen default λ=0.92 for tickers absent from t2's `vol_estimates.csv` — **no fitting on supplementary data** (`supp_fair_values_evidence.md` §3):

| asset | class | spot (2026-11-18) | σ_ewma | σ_yz | fair_vol (blend) | λ |
|---|---|---|---|---|---|---|
| RBLX | single_stock | 47.3300 | 0.896116 | 0.787115 | 0.841616 | 0.92 (frozen default) |
| SLV | commodity_etf | 40.7000 | 0.437438 | 0.419686 | 0.428562 | 0.92 (frozen default) |
| UNG | commodity_etf | 10.6100 | 0.503947 | 0.476029 | 0.489988 | 0.92 (frozen default) |
| USO | commodity_etf | 136.1100 | 0.460747 | 0.445305 | 0.453026 | 0.92 (frozen default) |

Source: `artifacts/supp_fair_values.csv` (label=SUPPLEMENTARY), sha256 `37ed3985f68bd38ff9d102d84905009910500c00f5fc5808bc9c1467ab198b7e` (recorded in `supp_candidates.log`); independent reviewer recompute in `supp_fairvol_recompute.json` (max |Δ| ≤ 2.2e-16, PASS).

### 12.4 Scan result — 0 candidates (honest negative; data-source limitation)

Supplementary scan under the **relaxed** filters (config_supp.yaml; `supp_candidates.log`, 2 scan events, both `gross_edge_candidates_n: 0`; `supp_facts.json`; `supp_narrative.md`):

- Configured universe: 10 tickers (`supp_facts.json#universe_map`); chains evaluated: 8 yfinance-chain tickers (SPY/QQQ/AAPL/MSFT re-fetched for last-close bid/ask + new RBLX/USO/SLV/UNG); BTC-USD uses the frozen Deribit path, GLD unchanged from official.
- Chain coverage: **0 active strikes / 27,489 skipped** across all 8 chain tickers (`supp_chain_summary.csv`; `supp_skipped.csv` per-strike reasons).
- Skip breakdown: **25,739** no-two-sided-quote (Yahoo returns bid=ask=0 for freshly traded strikes in the off-hours snapshot), **1,465** quote_age>72h (valid-spread but weeks-old), **285** spread-bound fail (27 >0.15 index_etf + 258 >0.25 single_stock). Of **1,613** two-sided-quote rows (bid>0 & ask>0), **all are stale** — minimum observed two-sided quote age ≈ 972 h > the relaxed 72 h cap, so **no two-sided quote is admissible** (`supp_cost_log.csv`; reviewer recompute `supp_skipped_recompute.json`, sub-category ordering nuance only, no numeric consequence).
- **Adjudication**: this is a data-source limitation (US closed-market snapshot at 02:37 ET; yfinance zeroes quotes off-hours), **not** a threshold artifact. No stale quotes were rolled back and nothing was fabricated (`supp_narrative.md`; `supp_scan.csv` emitted header-only).

This negative result is itself the sensitivity finding: even under relaxed two-sided-quote/age filters, the supplementary universe yields **no tradeable vol-arb candidates** on the test-window snapshot — mirroring the official run's equity SKIPPED-with-reason outcome.

### 12.5 Gross vs Net edge (frozen cost haircut)

The frozen cost model (two-regime effective spread; commission 0.65 USD/side; power-law impact exp 0.6, C0 10 bps @5% ADV, stress ×3; vix_threshold 25; spread_pctile 90 — all parameters logged in `supp_cost_log.csv`, identical to official `config.yaml`) was applied with **zero inputs**: `supp_net_edge.csv` is header-only (0 data rows) because 0 candidates survived the relaxed filters — nothing to haircut, nothing fabricated. Gross vs Net edge columns (gross_edge_vol_pts, cost_vol_pts, cost_pct_premium, net_edge_vol_pts, net_edge_pct_premium, status) are present and documented. No Gross/Net table rows can exist without candidates; the honest header-only output is the correct result (`supp_cost_log.csv#result.note`).

### 12.6 Reviewer audit (s5) — quarantine verification

`artifacts/supp_review.md` (reviewer-agent, 2026-11-19): **VERDICT PASS** — all 7 acceptance checks verified.

1. Official `config.yaml` byte-identical (sha `e5eaf888…`) + official dataset fingerprint recomputed `0902a616…` (match, n=133) — PASS
2. Relaxed filters ONLY in `config_supp.yaml`, only for supplementary outputs — PASS
3. No parameter re-tuning — frozen Gate B baseline preserved; n_trials.log unchanged (72, sha `9c3e19da…`); fair-vol recompute Δ≤2.2e-16 — PASS
4. Supplementary candidate count in `supp_candidates.log` (2 events, 0 candidates), NOT in n_trials.log — PASS
5. Quarantine re-hash of 68 baseline files: **66 byte-identical, 2 allowed deltas, 0 breaches, 0 missing** — allowed deltas: `data_fetch_log.jsonl` append-only growth 237→562 rows for supplementary fetches (official rows untouched; Leader adjudication 2026-11-19 NO BREACH) and `reviewer_reads.log` reviewer self-append — PASS
6. New fetches fully logged with hashes: raw_supp/ 162 payloads, 162/162 logged & matching; official raw/ 133/133 still logged — PASS
7. Wide-filter strikes got the honest cost haircut in `supp_net_edge.csv` (vacuous: 0 inputs) — PASS

### 12.7 Supplementary file inventory (all in `runs/volarb_20261118/`)

`config_supp.yaml` (project root) · `supp_dataset.fingerprint` · `supp_candidates.log` · `supp_test_window_reads.log` · `supp_ticker_verification.json` · `raw_supp/` (162 payloads) · `artifacts/supp_fair_values.csv` · `artifacts/supp_fair_values_evidence.md` · `artifacts/supp_facts.json` · `artifacts/supp_scan.csv` (header-only) · `artifacts/supp_net_edge.csv` (header-only) · `artifacts/supp_cost_log.csv` · `artifacts/supp_narrative.md` · `artifacts/supp_chain_summary.csv` · `artifacts/supp_selected_tickers.csv` · `artifacts/supp_skipped.csv` (27,489 rows) · `artifacts/supp_spot.csv` · `artifacts/supp_review.md` · `artifacts/supp_baseline_snapshot.json` · reviewer supp verification scripts + JSON outputs (`reviewer_supp_*.py` / `supp_final_checks.json`, `supp_final_quarantine.json`, `supp_fingerprint_recompute.json`, `supp_fairvol_recompute.json`, `supp_skipped_recompute.json`).

**New sheets in `arb_report.xlsx`** (supplementary, clearly labeled): `supp_scan` · `supp_candidates` · `supp_gross_vs_net` · `supp_review`. The 11 official sheets are byte-identical.

*Supplementary section assembled by report-synthesizer (s6) 2026-11-19; no official result was re-run or recomputed.*


---

## 13. Historical Equity Chain Probe (2025-01-15) — HISTORICAL-PROBE (user-requested 2026-11-19; separate from the official baseline and the Supplementary Sensitivity Run)

This section integrates the Historical Equity Chain Probe into the report package **without altering the official baseline (sections 1–11) or the Supplementary Sensitivity Run (section 12)**; the 11 official sheets and the 4 supplementary sheets of `arb_report.xlsx` remain byte-identical. It is assembled strictly from the h1–h5 member artifacts; the official run was **not** re-run or recomputed.

### 13.1 User scope (verbatim, 2026-11-19 19:58:55 +08:00)

> "Before we close the run, I want to see if historical equity option data is accessible. Please attempt to fetch historical option chains for SPY and AAPL using yfinance for a date within the test window (e.g., 2025-01-15). If it does provide data, run the scan on that specific date."

Authorization record: no formal authorization file exists — `approvals/hist_probe_authorization.json` was withdrawn at the user's direction and is intentionally absent (must not be recreated without fresh explicit user authorization); the probe's record of authority is `artifacts/historical_probe_verdict.json`, the h1 probe rows in `data_fetch_log.jsonl`, the h2 evidence note (`artifacts/hist_fair_values_evidence.md` + `hist_test_window_reads.log`), and the h5 reviewer audit (`artifacts/hist_review.md`).

### 13.2 Probe verdict (h1) — accessibility of historical chains

- **Verdict: `accessible=false`, `data_rows_total=0`** (`artifacts/historical_probe_verdict.json`, probe_date 2025-01-15, tickers SPY/AAPL).
- Verbatim yfinance errors (provider-data limitation — yfinance exposes only live/current expirations starting 2026-11-19; the requested 2025-01-15 expiration is not available):
  - SPY: "Expiration `2025-01-15` cannot be found. Available expirations are: [2026-11-19, 2026-11-20, 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-27, 2026-11-30, 2026-12-04, 2026-12-11, 2026-12-18, 2026-12-24, 2026-12-31, 2027-01-15, …]"
  - AAPL: "Expiration `2025-01-15` cannot be found. Available expirations are: [2026-11-20, 2026-11-23, 2026-11-25, 2026-11-27, 2026-12-04, 2026-12-11, 2026-12-18, 2026-12-24, 2026-12-31, 2027-01-15, …]"
- `hist_probe.fingerprint` is **0 bytes (empty)** — 0 payloads fetched; `raw_supp_hist/` is empty; the 2 probe attempts are logged in `data_fetch_log.jsonl` (rows ~563–565, status `skipped`, genuine errors, `sha=None` — failed fetches produce no payload).
- No genuine-data check was applicable (`quote_timestamp_check=n/a`); no stale quote was rolled back, nothing was substituted.

### 13.3 Fair-vol (h2) — HEADER-ONLY, frozen params cited not applied

- `artifacts/hist_fair_values.csv` — schema header + **0 data rows** (label HISTORICAL-PROBE; sha256 `98beb494e8d28239f594791d651a150810ee7a5ad24efb83aefa1b465f99440d`).
- Frozen parameters **cited, not applied** (no evaluation data existed): SPY/AAPL λ=0.915 (t2 `vol_estimates.csv`), YZ window=21 k=0.34, 50/50 blend (gate_b.json), BS European / binomial American — exactly the frozen set; would-be window assert (2020-01-01..2025-01-15) not exercised.
- `hist_test_window_reads.log` — HEADER-ONLY manifest (1 event, **n_payloads=0**): no test-window evaluation read performed; no fair-vol value emitted (`event_hash ed4b6227…`, label HISTORICAL-PROBE, task h2).

### 13.4 Scan (h3) — 0 candidates (honest negative)

- Filters: **official_strict** frozen values (`hist_facts.json#filters` — quote_age≤24h, spread equity 0.10/btc 0.15, min_oi 500, min_vol 100, |Δ|≥3.0 vol pts, z≥2.0, vix 25, pctile 90); **not** the config_supp relaxed filters.
- `hist_candidates.log` — 1 event (2026-11-19T20:27:47+0800): `universe_n: 0`, `gross_edge_candidates_n: 0`, `official_n_trials_untouched: true`, `supp_candidates_log_untouched: true`; config sha `e5eaf888…` (official config), hist_fair_values sha `98beb494…`.
- `artifacts/hist_scan.csv` — header-only (0 rows); reason: no genuine historical data for SPY/AAPL @ 2025-01-15 (h1 verdict). The negative result is itself the historical-probe finding.

### 13.5 Gross vs Net (h4) — frozen cost haircut, vacuous

- `artifacts/hist_net_edge.csv` — header-only (0 data rows): honest cost haircut executed with zero inputs; no substitution, no fabrication, no stale-quote fallback (`hist_cost_log.csv#result.note`).
- Frozen cost model (identical to official `config.yaml`): two-regime effective spread, commission 0.65/side, power-law impact exp 0.6 / C0 10 bps @5% ADV / stress ×3, vix 25, pctile 90, eff-spread fractions per asset class (`hist_cost_log.csv`).

### 13.6 Reviewer audit (h5) — quarantine verification

`artifacts/hist_review.md` (reviewer-agent, 2026-11-19): **VERDICT PASS (all 6 checks)** — probe honesty (verbatim yfinance errors; empty fingerprint; empty payload dir), official config/fingerprints untouched (`e5eaf888…`, `0902a616…` n=133, `b8ea2702…` n=162 all recomputed exact match), official `test_window_reads.log` sha256 `f729497fb5f60d5f…` unchanged (still exactly-one official read; 8 non-comment lines), hist reads logged SEPARATELY (`hist_test_window_reads.log`, n_payloads=0), hist_candidates.log separate from n_trials.log (`9c3e19da…` = 72, unchanged) and from supp_candidates.log (`00e26d75…`, unchanged), frozen thresholds with no re-calibration, probe fetches logged with errors and no fabrication (fetch log 565 rows unchanged; 2 probe rows sha=None/skipped). Quarantine vs pre-h baseline (66 files): **65 unchanged, 0 breaches, 0 missing** — the single allowed change is `analytical_note.md` (s6's authorized Supplementary section 12).

### 13.7 Historical-probe file inventory (all in `runs/volarb_20261118/`)

`hist_candidates.log` · `hist_test_window_reads.log` · `hist_probe.fingerprint` (0 B, no payloads) · `raw_supp_hist/` (empty) · `artifacts/historical_probe_verdict.json` · `artifacts/hist_fair_values.csv` (header-only) · `artifacts/hist_fair_values_evidence.md` · `artifacts/hist_facts.json` · `artifacts/hist_scan.csv` (header-only) · `artifacts/hist_net_edge.csv` (header-only) · `artifacts/hist_cost_log.csv` · `artifacts/hist_narrative.md` · `artifacts/hist_review.md` · `artifacts/hist_baseline_facts.json` · `artifacts/hist_baseline_snapshot.json` · `artifacts/hist_review_verify.json` · reviewer hist verification scripts (`reviewer_hist_*.py`).

**New sheets in `arb_report.xlsx`** (historical-probe, clearly labeled): `hist_probe` · `hist_scan` · `hist_gross_vs_net` · `hist_review`. The 11 official sheets and the 4 supplementary sheets are byte-identical.

*Historical-probe section assembled by report-synthesizer (h6) 2026-11-19; no official or supplementary result was re-run or recomputed.*
