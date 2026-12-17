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
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:     # an empty table written without columns
        return pd.DataFrame()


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
                "gives it back, and more, when the underlying gaps. This is the expected profile of a "
                "short-volatility, delta-hedged book.")
    elif js >= 0 > ns:
        tail = ("Jump days were profitable and the losses accrued on ordinary days. That is the profile of a "
                "long-gamma book, so the loss is not a tail-day phenomenon.")
    elif js < 0 and ns < 0:
        tail = "Both jump days and ordinary days lost money."
    else:
        tail = "Both jump days and ordinary days made money."
    return f"{head} {tail}"


def iv_level_sentence(lvl: dict, short_n, long_n) -> str:
    """How the snapshot's IV level compares with the test window, driven by the numbers."""
    snap, mean = (lvl or {}).get("vix_snapshot"), (lvl or {}).get("vix_test_mean")
    if snap is None or mean is None or not mean:
        return ""
    head = (f"The replay holds every contract at its snapshot IV. VIX was {snap:.2f} at the snapshot and "
            f"averaged {mean:.2f} over the test window.")
    ratio = snap / mean

    def effects(short_verb, long_text):
        parts = []
        if short_n:
            parts.append(f"{short_verb} what the {short_n} short-vol tickets would have collected")
        if long_n:
            parts.append(f"{long_text} of the {long_n} long-vol tickets")
        return " and ".join(parts) if parts else "changes the result"

    if ratio > 1.1:
        tail = ("Implied vols were therefore probably higher at the snapshot than during most of the window, "
                f"so the replay likely {effects('overstates', 'understates the cost')}. Read the P&L mainly as "
                "a statement about that IV level, not about the contracts.")
    elif ratio < 0.9:
        tail = ("Implied vols were therefore probably lower at the snapshot than during most of the window, "
                f"so the replay likely {effects('understates', 'overstates the value')}.")
    else:
        tail = "The snapshot's IV level is close to the window's average, so this assumption is less distorting."
    return f"{head} {tail}\n"


SYNTHETIC_BANNER = ("SYNTHETIC SAMPLE DATA: the prices, dividends, VIX, rates and option quotes in this run are "
                    "invented (examples/synthetic) and say nothing about real markets.")


def first_ticket_sentence(t: dict, u: dict, facts: dict, per_ticket: pd.DataFrame, synthetic: bool) -> str:
    """Plain-language reading of the top-ranked ticket: why it is on the list, what it shows."""
    put = t["option_type"] == "put"
    S, K = float(u["spot"]), float(t["strike"])
    gap, iv, fair = float(u["divergence_vol_pts"]), float(t["iv_pct"]), 100 * float(t["fair_vol"])
    n, alpha = facts.get("universe_n"), facts.get("fdr_alpha", 0.05)
    side = "sell volatility (short vol)" if t["side"] == "short_vol" else "buy volatility (long vol)"
    where = f"{abs(K / S - 1) * 100:.0f}% {'below' if K < S else 'above'}"
    data = " on synthetic data" if synthetic else ""
    L = [f"**Why {t['ticket_id']} made the list{data}.** {t['instrument']} is a {t['option_type']} with strike "
         f"{K:g} USD expiring {t['expiry']}, {where} the {S:.2f} USD spot. Its bid/ask mid of {float(u['mid']):.3f} "
         f"USD implies a volatility of {iv:.1f}%, against the fair-vol benchmark of {fair:.1f}%: "
         f"{abs(gap):.1f} vol points {'higher' if gap > 0 else 'lower'}. That is the most unusual gap among the "
         f"{n} screened contracts (z = {float(t['z_score']):.2f}). A round trip would cost about "
         f"{float(u['cost_usd_roundtrip']):.2f} USD per contract (part of the {float(u['ask']) - float(u['bid']):.2f} "
         f"USD bid-ask spread plus commissions), or {float(t['cost_vol_pts']):.2f} vol points, so "
         f"{float(t['net_edge_vol_pts']):.2f} vol points of the gap remain after costs. That makes it the top "
         f"candidate to {side}."]
    concl = (f"**What we can conclude.** Very little. On its own its p-value is {float(u['p_value']):.3f}, but "
             f"{n} contracts were tested at once; after the Benjamini-Hochberg correction its q-value is "
             f"{float(t['fdr_q']):.2f}, far above {alpha:g}, so we cannot tell this gap apart from the ordinary "
             f"spread expected among {n} contracts.")
    if put and K < S and gap > 0:
        concl += (" It is also a low-strike put, and those normally trade at a higher IV than a flat benchmark "
                  "(the index skew), so the gap is expected rather than a sign of mispricing.")
    L.append(concl)
    if len(per_ticket):
        r = per_ticket[(per_ticket["scenario"] == "official") & (per_ticket["ticket_id"] == t["ticket_id"])]
        if len(r):
            L.append(f"In the official scenario replay it netted {_usd(float(r['net_usd'].iloc[0]))} USD, but "
                     "that replay holds the snapshot IV fixed, so it describes the assumption more than the "
                     "contract.")
    return "\n\n".join(L) + "\n"


def write_reports(cfg: dict, out) -> None:
    out = Path(out)
    est, uni, tix = _read(out, "estimators.csv"), _read(out, "screen_universe.csv"), _read(out, "tickets.csv")
    sens, per_t = _read(out, "cost_sensitivity.csv"), _read(out, "per_ticket.csv")
    jumps, pdly = _read(out, "jump_days.csv"), _read(out, "portfolio_daily_official.csv")
    summary, checks, manifest = _j(out, "summary.json"), _j(out, "checks.json"), _j(out, "data_manifest.json")
    facts, fair = summary.get("scan", {}), summary.get("fair_vol", {})
    sym = fair.get("symbol") or cfg["underlying"]["symbol"]
    mult = cfg["underlying"]["contract_multiplier"]
    synthetic = bool(summary.get("synthetic_data"))

    # --- workbook ---------------------------------------------------------------------
    check_df = pd.DataFrame(checks.get("checks", []))
    lineage = pd.DataFrame([{"input": k, **v} for k, v in manifest.get("inputs", {}).items()])
    overview = pd.DataFrame([
        ("data", SYNTHETIC_BANNER if synthetic else "market data fetched by volarb fetch (see Data_Lineage)"),
        ("result", facts.get("outcome")),
        ("run_id", summary.get("run_id")),
        ("what this is", "volatility screen + cost sensitivity + rolling SCENARIO replay (not a causal backtest)"),
        ("snapshot_time_utc", manifest.get("snapshot_time_utc")),
        ("valuation_date", fair.get("valuation_date")),
        ("symbol", sym),
        ("fair_vol (decimal)", fair.get("fair_vol")),
        ("dividend_yield (decimal)", fair.get("dividend_yield")),
        ("annualization_days", cfg["volatility"]["annualization_days"]),
        ("screened universe", facts.get("universe_n")),
        ("FDR-significant at alpha", facts.get("fdr_significant_n")),
        ("candidates (net edge > 0)", facts.get("candidate_n")),
        ("tickets simulated", facts.get("tickets_n")),
        ("official scenario net USD", summary.get("scenarios", {}).get("official", {}).get("net_usd")),
        ("all independent checks passed", checks.get("all_passed")),
        ("independent checks passed / failed / skipped",
         f"{checks.get('passed_n')} / {checks.get('failed_n')} / {checks.get('skipped_n')}"),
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
    if synthetic:
        L.append(f"> **{SYNTHETIC_BANNER}**\n")
    L.append("Generated by `volarb` from this run's output files. Every number below is in a CSV/JSON "
             "file in the same directory.\n")
    L.append("## 1. What this run is\n")
    L.append(f"A **volatility screen and cost-sensitivity analysis** for listed {sym} options, followed by a "
             "**scenario simulation** of delta-hedged positions. The simulation is not a causal historical "
             "backtest: the contracts and their implied volatility were taken from one option snapshot "
             f"(captured {manifest.get('snapshot_time_utc')}), which is later than the simulated period, and "
             "every position is assumed entered on the first day of the test window. No historical option "
             "prices are used. The P&L therefore shows how these positions would have behaved along the "
             f"realized {sym} path under declared assumptions; it is not evidence that the strategy was or is "
             "profitable.\n")
    L.append("## 2. Volatility estimators: agreement vs prediction\n")
    if len(est):
        L.append(_md_table(est, ["estimator", "params", "val_rmse", "forecast_rmse_val"]))
    L.append("\n`val_rmse` (the selection metric) measures agreement with the trailing "
             "21-day close-to-close volatility on the same dates; close_to_close scores 0 because it is the "
             "benchmark. It says nothing about the future. `forecast_rmse_val` measures how well each "
             "estimator, known on day t, predicts realized volatility over the next "
             f"{cfg['volatility']['window']} days within the validation window. Only the second is evidence "
             "of predictive ability, and neither shows that an option flagged by the screen is mispriced.\n")
    L.append("## 3. Fair vol and pricing-consistency checks\n")
    L.append(f"Fair vol at {fair.get('valuation_date')}: {_f(fair.get('fair_vol'), 6)} "
             f"= {_f(fair.get('w_ewma'), 2)} x EWMA {_f(fair.get('sigma_ewma'), 6)} + "
             f"{_f(fair.get('w_yz'), 2)} x Yang-Zhang {_f(fair.get('sigma_yz'), 6)} "
             f"(annualized with {cfg['volatility']['annualization_days']} trading days). It is one number for "
             "every strike and expiry: the benchmark has no smile or term structure. Dividend yield used in "
             f"pricing: {_f(fair.get('dividend_yield'), 4)} ({fair.get('dividend_yield_source')}).\n")
    if pc:
        L.append(f"Largest gaps across the screened instruments (vol points): Black-Scholes inversion "
                 f"{pc['inversion_error_vol_pts']:.2e}, binomial {pc['binomial_iv_diff_vol_pts']:.3f}, "
                 f"trinomial {pc['trinomial_iv_diff_vol_pts']:.3f}, Monte-Carlo {pc['mc_iv_diff_vol_pts']:.3f}.\n")
    am = facts.get("american_premium_vol_pts")
    if am:
        L.append(f"Early exercise: {sym} options are American, but IVs here are European-equivalent "
                 "(Black-Scholes-Merton). Priced at fair vol on a binomial tree, the American early-exercise "
                 f"premium is worth a median {am['median']:.3f} and at most {am['max']:.3f} vol points across "
                 "the screened contracts; a European-equivalent IV overstates volatility by about that much.\n")
    L.append("These are **numerical consistency checks**: they confirm that the pricing engines agree and "
             "that inverting a price recovers the volatility put in. They cannot show that fair vol "
             "forecasts future realized volatility, or that any option is mispriced.\n")
    L.append("## 4. Screen\n")
    L.append(f"{facts.get('quotes_n')} {sym} options in the snapshot, {facts.get('two_sided_n')} with two-sided "
             f"quotes, {facts.get('filtered_n')} pass the spread, liquidity, quote-age, expiry and moneyness "
             f"filters, and {facts.get('universe_n')} of those have an implied vol inside the no-arbitrage "
             f"bounds (the screened universe). Regime "
             f"{facts.get('regime')} (VIX {_f(facts.get('vix_close'), 2)}). Divergence mean "
             f"{_f(facts.get('divergence_mean_vol_pts'), 3)} vol pts, sd {_f(facts.get('divergence_sd_vol_pts'), 3)}. "
             f"Material (|z| and |divergence| thresholds): {facts.get('material_n')}. Significant after "
             f"Benjamini-Hochberg at {facts.get('fdr_alpha')}: {facts.get('fdr_significant_n')} "
             f"(smallest q {_f(facts.get('min_q'), 3)}). Contracts with positive net edge after costs: "
             f"{facts.get('candidate_n')}; the top {facts.get('tickets_n')} by |z| become tickets "
             f"({facts.get('short_vol_n')} short vol, {facts.get('long_vol_n')} long vol).\n")
    if facts.get("outcome"):
        L.append(f"**{facts['outcome']}**\n")
    for d in facts.get("duplicate_chain_rows") or []:
        L.append(f"Duplicate input: {d['contract']} appears on lines {', '.join(map(str, d['csv_lines']))} of the "
                 "option-chain CSV with identical quotes; it was screened once.\n")
    L.append("The z-scores compare contracts with each other on one snapshot. A uniform offset between "
             "IV and fair vol (for example from the variance risk premium, which usually keeps index IV "
             "above realized vol) moves every divergence the same way and leaves the z-scores unchanged. "
             "Because fair vol is flat across strikes, the index skew (higher IV on out-of-the-money puts) "
             "is read as divergence, so the extreme z-scores tend to be low-strike puts.\n")
    if len(tix):
        L.append(_md_table(tix.head(10), ["ticket_id", "instrument", "side", "entry_date", "z_score",
                                          "gross_edge_vol_pts", "cost_vol_pts", "net_edge_vol_pts"]))
        L.append("")
        u = uni.set_index("instrument").loc[tix.iloc[0]["instrument"]].to_dict() if len(uni) else None
        if u:
            L.append(first_ticket_sentence(tix.iloc[0].to_dict(), u, facts, per_t, synthetic))
    L.append("## 5. Scenario simulation and cost sensitivity\n")
    L.append("Rolling replay: no listing dates are available, so each ticket is replayed as the same trade "
             "repeated back to back from test_start: a contract with the ticket's moneyness and days to expiry, "
             "struck at moneyness x spot on the day it is opened, settled at intrinsic value on the first "
             "trading day on or after its expiry and replaced at once. The contract open on test_end is closed "
             "at model value.\n")
    L.append(f"Assumptions: constant IV equal to the snapshot IV; first trade on test_start; daily "
             f"Black-Scholes-Merton marks; delta hedge in {sym} shares ({mult} per contract) that receives, or "
             "if short pays, the actual cash dividends on ex-dates; option spread cost = fraction x snapshot "
             "relative spread; hedge cost in bps per rebalance; borrow fee on a short hedge; power-law impact "
             "above a share of dollar ADV; commission on every opening trade and on the final close; interest on "
             "the cash balance at the 3-month Treasury rate; spread paid on opening trades and on the final "
             "close, not at expiry.\n")
    L.append(iv_level_sentence(summary.get("iv_level", {}), facts.get("short_vol_n"), facts.get("long_vol_n")))
    if len(sens):
        money = ["gross_usd", "dividend_usd", "interest_usd", "costs_usd", "net_usd", "max_drawdown_usd"]
        L.append(_md_table(sens, ["scenario", "rolls", "gross_usd", "dividend_usd", "interest_usd", "costs_usd",
                                  "net_usd", "sharpe_ann", "max_drawdown_usd"], {c: _usd for c in money}))
        st = sc.get("cost_stress_3x")
        if off and st:
            turn = "turns" if (off["net_usd"] >= 0) != (st["net_usd"] >= 0) else "moves"
            L.append(f"\n**Cost sensitivity in one line:** tripling every trading cost {turn} the official net of "
                     f"{_usd(off['net_usd'])} USD into {_usd(st['net_usd'])} USD (costs rise from "
                     f"{_usd(off['costs_usd'])} to {_usd(st['costs_usd'])} USD).")
        L.append("\nIdentity on every row and every scenario: net = gross + dividends + interest - costs "
                 "(check R5).\n")
        if off:
            dsr = off.get("deflated_sharpe_p")
            L.append(f"Official scenario: gross {_usd(off.get('gross_usd'))}, dividends {_usd(off.get('dividend_usd'))}, "
                     f"interest {_usd(off.get('interest_usd'))}, "
                     f"costs {_usd(off.get('costs_usd'))}, net {_usd(off.get('net_usd'))} USD. Deflated Sharpe "
                     f"ratio (probability that the true Sharpe ratio exceeds the benchmark expected from "
                     f"{summary.get('n_trials')} trials): {'n/a' if dsr is None or pd.isna(dsr) else f'{dsr:.2e}'}.\n")
            g, i = off.get("gross_usd") or 0.0, off.get("interest_usd") or 0.0
            if abs(i) > abs(g):
                L.append(f"Interest ({_usd(i)}) is larger in size than the gross trading P&L ({_usd(g)}): the "
                         "net result depends more on the financing assumption than on the positions.\n")
    L.append("## 6. Jump days\n")
    L.append(jump_sentence(summary.get("jump_decomposition", {})) + "\n")
    jc = cfg["simulation"]["jump"]
    L.append(f"Jump day: |{sym} daily return| >= max({jc['sigma_multiple']} x {jc['window']}-day sigma, "
             f"{100 * float(jc['min_abs_return']):g}%). Jump-day and non-jump sums add up to the total; the "
             "non-jump mean is over non-jump days only.\n")
    L.append("## 7. Independent checks\n")
    if len(check_df):
        L.append(f"{checks.get('passed_n')} passed, {checks.get('failed_n')} failed, "
                 f"{checks.get('skipped_n')} skipped.\n")
        L.append(_md_table(check_df, ["check", "status", "max_abs_diff", "tolerance"],
                           {"max_abs_diff": lambda v: "-" if pd.isna(v) else f"{v:.2e}",
                            "tolerance": lambda v: "-" if pd.isna(v) else f"{v:.0e}"}))
        for c in checks.get("checks", []):
            if c["status"] == "SKIPPED":
                L.append(f"\n- Skipped, {c['check']}: {c['detail']}")
        d1 = checks.get("diagnostics", {}).get("D1_iv_minus_vendor_iv_vol_pts")
        if d1:
            L.append(f"\nDiagnostic: our IV minus the IV Yahoo Finance reports ranges {d1['min']:.2f} to "
                     f"{d1['max']:.2f} vol pts (median {d1['median']:.2f}, {d1['n']} contracts). Yahoo's figure "
                     "is computed by the vendor with its own inputs and is not used by the screen.\n")
    L.append("## 8. Limitations\n")
    for item in [
        "Scenario, not backtest: contracts and IV come from a snapshot later than the simulated period; each "
        "ticket is replayed as a rolling trade of the same moneyness and tenor, not as the listed contract.",
        "Constant IV: the option is marked at one IV for its whole life, so vega P&L is absent.",
        "European-equivalent IV and marks for American options; early exercise is not simulated.",
        "Dividends: pricing uses one continuous yield; the hedge receives the actual discrete dividends.",
        "The fair-vol benchmark is flat across strikes and expiries; skew is read as divergence.",
        "Quotes come from Yahoo Finance's delayed snapshot, not a consolidated real-time feed; bid, ask and "
        "the spot close are not synchronised.",
        "Financing: the cash balance earns or pays US Treasury rates; broker rates differ.",
    ]:
        L.append(f"- {item}")
    (out / "analytical_note.md").write_text("\n".join(L) + "\n", encoding="utf-8")
