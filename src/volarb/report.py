"""Workbook and analytical note, generated only from the run's output files.

Interpretive sentences (for example, whether losses concentrate on jump days) are chosen
from the signs of the computed numbers, so the narrative cannot contradict the tables.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _read(out: Path, name: str) -> pd.DataFrame:
    p = out / name
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 0 else pd.DataFrame()


def _j(out: Path, name: str) -> dict:
    p = out / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _usd(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:,.2f}"


def _f(x, nd=4) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{nd}f}"


def _md_table(df: pd.DataFrame, cols, fmt=None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        cells = []
        for c, v in zip(cols, r):
            f = fmt.get(c)
            cells.append(f(v) if f else (f"{v:.4f}" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def jump_sentence(j: dict) -> str:
    """Plain-language reading of the jump decomposition, driven by the signs."""
    if not j or not j.get("jump_days"):
        return "No jump days occurred in the simulated window."
    js, ns, tot = j["jump_sum_usd"], j["non_jump_sum_usd"], j["total_usd"]
    head = (f"{j['jump_days']} jump days contributed {_usd(js)} USD ({j['jump_days_positive']} positive, "
            f"{j['jump_days_negative']} negative); the other {j['non_jump_days']} days contributed {_usd(ns)} USD "
            f"(mean {_usd(j['non_jump_mean_usd'])} per day). Total {_usd(tot)} USD.")
    if js < 0 <= ns:
        tail = ("Losses are concentrated on jump days: the book earns a small amount on ordinary days and "
                "gives it back, and more, when BTC gaps. This is the expected profile of a short-volatility, "
                "delta-hedged book.")
    elif js >= 0 > ns:
        tail = ("Jump days were profitable and the losses accrued on ordinary days. That is the profile of a "
                "long-gamma book, so the loss is not a tail-day phenomenon.")
    elif js < 0 and ns < 0:
        tail = "Both jump days and ordinary days lost money."
    else:
        tail = "Both jump days and ordinary days made money."
    return f"{head} {tail}"


def write_reports(cfg: dict, out) -> None:
    out = Path(out)
    est, uni, tix = _read(out, "estimators.csv"), _read(out, "screen_universe.csv"), _read(out, "tickets.csv")
    sens, per_t = _read(out, "cost_sensitivity.csv"), _read(out, "per_ticket.csv")
    jumps, pdly = _read(out, "jump_days.csv"), _read(out, "portfolio_daily_official.csv")
    summary, checks, manifest = _j(out, "summary.json"), _j(out, "checks.json"), _j(out, "data_manifest.json")
    facts, fair = summary.get("scan", {}), summary.get("fair_vol", {})

    # --- workbook ---------------------------------------------------------------------
    check_df = pd.DataFrame(checks.get("checks", []))
    lineage = pd.DataFrame([{"input": k, **v} for k, v in manifest.get("inputs", {}).items()])
    overview = pd.DataFrame([
        ("run_id", summary.get("run_id")),
        ("what this is", "volatility screen + cost sensitivity + SCENARIO simulation (not a causal backtest)"),
        ("snapshot_time_utc", manifest.get("snapshot_time_utc")),
        ("valuation_date", fair.get("valuation_date")),
        ("fair_vol (decimal)", fair.get("fair_vol")),
        ("annualization_days", cfg["volatility"]["annualization_days"]),
        ("screened universe", facts.get("universe_n")),
        ("FDR-significant at alpha", facts.get("fdr_significant_n")),
        ("tickets (net edge > 0)", facts.get("candidate_n")),
        ("official scenario net USD", summary.get("scenarios", {}).get("official", {}).get("net_usd")),
        ("all independent checks passed", checks.get("all_passed")),
    ], columns=["item", "value"])
    with pd.ExcelWriter(out / "arb_report.xlsx", engine="openpyxl") as xw:
        overview.to_excel(xw, sheet_name="Overview", index=False)
        est.to_excel(xw, sheet_name="Estimators", index=False)
        uni.to_excel(xw, sheet_name="Screen_Universe", index=False)
        tix.to_excel(xw, sheet_name="Tickets", index=False)
        sens.to_excel(xw, sheet_name="Cost_Sensitivity", index=False)
        per_t.to_excel(xw, sheet_name="Per_Ticket_Scenarios", index=False)
        pdly.to_excel(xw, sheet_name="Portfolio_Daily_Official", index=False)
        jumps.to_excel(xw, sheet_name="Jump_Days", index=False)
        pd.DataFrame([summary.get("jump_decomposition", {})]).to_excel(xw, sheet_name="Jump_Decomposition", index=False)
        check_df.to_excel(xw, sheet_name="Independent_Checks", index=False)
        lineage.to_excel(xw, sheet_name="Data_Lineage", index=False)

    # --- note -------------------------------------------------------------------------
    sc = summary.get("scenarios", {})
    off = sc.get("official", {})
    pc = facts.get("pricing_consistency_max_abs_vol_pts", {})
    L = []
    L.append(f"# Analytical note: run `{summary.get('run_id')}`\n")
    L.append("Generated by `volarb` from this run's output files. Every number below is in a CSV/JSON "
             "file in the same directory.\n")
    L.append("## 1. What this run is\n")
    L.append("A **volatility screen and cost-sensitivity analysis** for Deribit BTC options, followed by a "
             "**scenario simulation** of delta-hedged positions. The simulation is not a causal historical "
             "backtest: the contracts and their implied volatility were taken from one option snapshot "
             f"(captured {manifest.get('snapshot_time_utc')}), which is later than the simulated period, and "
             "positions are assumed entered on each contract's listing date. No historical option prices "
             "are used. The P&L therefore shows how these positions would have behaved along the realized "
             "BTC path under declared assumptions; it is not evidence that the strategy was or is "
             "profitable.\n")
    L.append("## 2. Volatility estimators: agreement vs prediction\n")
    if len(est):
        L.append(_md_table(est, ["estimator", "params", "val_rmse", "forecast_rmse_val"]))
    L.append("\n`val_rmse` (the selection metric of the published run) measures agreement with the trailing "
             "21-day close-to-close volatility on the same dates; close_to_close scores 0 because it is the "
             "benchmark. It says nothing about the future. `forecast_rmse_val` measures how well each "
             "estimator, known on day t, predicts realized volatility over the next "
             f"{cfg['volatility']['window']} days within the validation window. Only the second is evidence "
             "of predictive ability, and neither shows that an option flagged by the screen is mispriced.\n")
    L.append("## 3. Fair vol and pricing-consistency checks\n")
    L.append(f"Fair vol at {fair.get('valuation_date')}: {_f(fair.get('fair_vol'), 6)} "
             f"= {_f(fair.get('w_ewma'), 2)} x EWMA {_f(fair.get('sigma_ewma'), 6)} + "
             f"{_f(fair.get('w_yz'), 2)} x Yang-Zhang {_f(fair.get('sigma_yz'), 6)} "
             f"(annualized with {cfg['volatility']['annualization_days']} days). It is one number for every "
             "strike and expiry: the benchmark has no smile or term structure.\n")
    if pc:
        L.append(f"Largest gaps across the screened instruments (vol points): Black-Scholes inversion "
                 f"{pc['inversion_error_vol_pts']:.2e}, binomial {pc['binomial_iv_diff_vol_pts']:.3f}, "
                 f"trinomial {pc['trinomial_iv_diff_vol_pts']:.3f}, Monte-Carlo {pc['mc_iv_diff_vol_pts']:.3f}.\n")
    L.append("These are **numerical consistency checks**: they confirm that the pricing engines agree and "
             "that inverting a price recovers the volatility put in. They cannot show that fair vol "
             "forecasts future realized volatility, or that any option is mispriced.\n")
    L.append("## 4. Screen\n")
    L.append(f"{facts.get('quotes_n')} BTC options in the snapshot, {facts.get('two_sided_n')} with two-sided "
             f"quotes, {facts.get('universe_n')} pass the spread, liquidity and quote-age filters. Regime "
             f"{facts.get('regime')} (VIX {_f(facts.get('vix_close'), 2)}). Divergence mean "
             f"{_f(facts.get('divergence_mean_vol_pts'), 3)} vol pts, sd {_f(facts.get('divergence_sd_vol_pts'), 3)}. "
             f"Material (|z| and |divergence| thresholds): {facts.get('material_n')}. Significant after "
             f"Benjamini-Hochberg at {facts.get('fdr_alpha')}: {facts.get('fdr_significant_n')} "
             f"(smallest q {_f(facts.get('min_q'), 3)}). Tickets with positive net edge after costs: "
             f"{facts.get('candidate_n')} ({facts.get('short_vol_n')} short vol, {facts.get('long_vol_n')} long vol).\n")
    L.append("The z-scores compare instruments with each other on one snapshot. A uniform offset between "
             "IV and fair vol (for example from the annualization convention, or from the variance risk "
             "premium) moves every divergence the same way and leaves the z-scores unchanged.\n")
    if len(tix):
        L.append(_md_table(tix.head(10), ["ticket_id", "instrument", "side", "entry_date", "z_score",
                                          "gross_edge_vol_pts", "cost_vol_pts", "net_edge_vol_pts"]))
        L.append("")
    L.append("## 5. Scenario simulation and cost sensitivity\n")
    L.append("Assumptions: constant IV equal to the snapshot mark IV; entry on the listing date; daily "
             "Black-Scholes marks; delta hedge in spot; option spread cost = fraction x snapshot relative "
             "spread; hedge cost in bps per rebalance; power-law impact above a share of ADV; commission per "
             "contract per side; interest on the cash balance at US Treasury rates; exit at the end of the "
             "test window at model value less half the spread.\n")
    if len(sens):
        L.append(_md_table(sens, ["scenario", "rebalances", "gross_usd", "interest_usd", "costs_usd", "net_usd",
                                  "sharpe_ann", "max_drawdown_usd"],
                           {c: _usd for c in ["gross_usd", "interest_usd", "costs_usd", "net_usd", "max_drawdown_usd"]}))
        L.append("\nIdentity on every row and every scenario: net = gross + interest - costs (check R5).\n")
        if off:
            dsr = off.get("deflated_sharpe_p")
            L.append(f"Official scenario: gross {_usd(off.get('gross_usd'))}, interest {_usd(off.get('interest_usd'))}, "
                     f"costs {_usd(off.get('costs_usd'))}, net {_usd(off.get('net_usd'))} USD. Deflated Sharpe "
                     f"ratio (probability that the true Sharpe ratio exceeds the benchmark expected from "
                     f"{summary.get('n_trials')} trials): {'n/a' if dsr is None or pd.isna(dsr) else f'{dsr:.2e}'}.\n")
            g, i = off.get("gross_usd") or 0.0, off.get("interest_usd") or 0.0
            if abs(i) > abs(g):
                L.append(f"Interest ({_usd(i)}) is larger in size than the gross trading P&L ({_usd(g)}): the "
                         "net result depends more on the financing assumption than on the positions.\n")
    L.append("## 6. Jump days\n")
    L.append(jump_sentence(summary.get("jump_decomposition", {})) + "\n")
    L.append("Jump day: |BTC daily return| >= max(2 x 21-day sigma, 5%). Jump-day and non-jump sums add up "
             "to the total; the non-jump mean is over non-jump days only.\n")
    L.append("## 7. Independent checks\n")
    if len(check_df):
        L.append(_md_table(check_df, ["check", "status", "max_abs_diff", "tolerance"],
                           {"max_abs_diff": lambda v: f"{v:.2e}", "tolerance": lambda v: f"{v:.0e}"}))
        d1 = checks.get("diagnostics", {}).get("D1_mid_iv_minus_mark_iv_vol_pts")
        if d1:
            L.append(f"\nDiagnostic: IV implied by the bid/ask mid minus Deribit mark IV ranges "
                     f"{d1['min']:.2f} to {d1['max']:.2f} vol pts (median {d1['median']:.2f}).\n")
    L.append("## 8. Limitations\n")
    for item in [
        "Scenario, not backtest: contracts and IV come from a snapshot later than the simulated period.",
        "Constant IV: the option is marked at one IV for its whole life, so vega P&L is absent.",
        f"Annualization: daily vol is annualized with {cfg['volatility']['annualization_days']} days while "
        "time to expiry uses 365-day years; BTC trades every calendar day.",
        "The fair-vol benchmark is flat across strikes and expiries; skew is read as divergence.",
        "Financing: the cash balance earns or pays US Treasury rates, and a short BTC hedge pays no "
        "borrow fee. Deribit funding and BTC lending rates differ.",
        "Commission uses a US-listed-option figure per contract; Deribit fees differ.",
        "Exchange, custody and counterparty risk are not modelled.",
    ]:
        L.append(f"- {item}")
    (out / "analytical_note.md").write_text("\n".join(L) + "\n", encoding="utf-8")
