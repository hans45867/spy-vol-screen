# Provenance: the scripts that produced the published run

These are the programs named in the published analytical note of run `volarb_20261118`,
plus the corrected P&L engine from the follow-up audit run `volarb_20261122`. They are kept
as an as-run record. **The maintained implementation is `src/volarb`**, which reproduces the
published screen exactly and the corrected P&L (see the README).

Changes made for publication: each absolute path from the original machine was replaced by
`PROJECT_ROOT + "<relative path>"`, with
`PROJECT_ROOT = os.environ.get("VOLARB_PROJECT_ROOT", ".")` inserted near the top of the file.
Nothing else was edited, so the comments still describe the original run.

To run them you need the original project layout (`config.yaml` and
`runs/volarb_20261118/raw/...`) under `VOLARB_PROJECT_ROOT`. The cached payloads are not
redistributed, so in practice these scripts document what was done; use `volarb` to run it.

| file | stage | note |
|---|---|---|
| `volarb_20261118/scripts/fetch_phase_a.py`, `fetch_deribit_phase_a.py`, `consolidate_phase_a.py` | N2 data fetch and consolidation | writes `raw/`, `data_fetch_log.jsonl`, `deribit_quote_profile.csv` |
| `volarb_20261118/scripts/vol_estimators.py` | N3 estimator evidence | needs `arch` |
| `volarb_20261118/scripts/pricing_models.py`, `calibrate_pricing_models.py`, `probe_vol_consistency.py` | N4 pricing models | consistency checks, not predictive evidence |
| `volarb_20261118/scripts/fair_vol_surface.py` | N5 fair-vol surface | |
| `volarb_20261118/scripts/scan_iv_fair.py` | N6 scan, FDR, tickets | |
| `volarb_20261118/scripts/backtest_engine.py`, `cost_sensitivity.py` | N7 P&L as published | **contains the sign-convention defect** (errata E1) and the jump-overlay date bug (E2) |
| `volarb_20261118/review/reviewer_*.py` | N8 independent review | |
| `volarb_20261122_correction/backtest_engine_v3.py`, `test_sign_convention.py` | corrected P&L engine and its tests | basis of `volarb.simulate` |
