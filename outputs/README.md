# Outputs

| directory | what it is |
|---|---|
| [`volarb_20261118_corrected/`](volarb_20261118_corrected) | **Current results of the published run.** `volarb run --config config/published_run_volarb_20261118.yaml` on the run's cached payloads: same screen and tickets, corrected scenario-simulation accounting, independent checks (all PASS). Start with `analytical_note.md` and `arb_report.xlsx`. |
| [`volarb_20261118_sensitivity_ann365/`](volarb_20261118_sensitivity_ann365) | The same run with daily vol annualized over 365 instead of 252 days (`config/sensitivity_annualization_365.yaml`). A disclosed sensitivity, not a replacement result. |
| [`archive/volarb_20261118_as_published/`](archive/volarb_20261118_as_published) | The note and workbook as first published, byte-for-byte. Superseded; see [`docs/ERRATA_volarb_20261118.md`](../docs/ERRATA_volarb_20261118.md). |

The P&L in all of these is a **scenario simulation**: contracts and implied volatility come
from the 2026-11-18 Deribit snapshot, which is later than the simulated period. It is not a
causal historical backtest and not evidence of a profitable strategy.
