"""End-to-end run: calibrate -> screen -> scenario simulation -> independent checks -> report.

Stages and what each may read:
  calibrate  spot history before test_start only; writes frozen_params.json
  screen     frozen parameters + the option snapshot + spot up to the valuation date
  simulate   tickets + spot/VIX/rates up to test_end + the snapshot's IV and spreads
  check      raw input files + the outputs above (recompute.py)
  report     outputs above -> arb_report.xlsx, analytical_note.md
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import split_dates
from .data import Dataset, dividend_yield, load_dataset
from .errors import CheckFailedError, ConfigError
from .recompute import run_checks
from .report import write_reports
from .scan import fair_vol_surface, quote_table, run_scan, screen_universe
from .simulate import (PNL_COLUMNS, Market, daily_metrics, deflated_sharpe, jump_decomposition,
                       portfolio_daily, run_scenarios)
from .vol_estimators import evaluate_estimators, fair_vol_at


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    raise TypeError(type(o))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def calibrate(cfg: dict, ds: Dataset, out: Path) -> dict:
    """Fit and select on train/validation; freeze the result."""
    rows, lam, trials = evaluate_estimators(ds.spot, cfg)
    est = pd.DataFrame(rows)
    est.to_csv(out / "estimators.csv", index=False)
    (out / "n_trials.log").write_text("\n".join(trials) + f"\nn_trials_total={len(trials)}\n", encoding="utf-8")
    frozen = {
        "run_id": cfg["run_id"], "config_sha256": cfg["_config_sha256"],
        "spot_sha256": ds.files["spot"]["sha256"],
        "calibration_input_last_date": str(ds.spot.index[ds.spot.index < split_dates(cfg)["test_start"]].max().date()),
        "ewma_lambda": lam, "yang_zhang_window": int(cfg["volatility"]["window"]),
        "yang_zhang_k": float(cfg["volatility"]["yang_zhang_k"]),
        "annualization_days": float(cfg["volatility"]["annualization_days"]),
        "blend_weights": cfg["volatility"]["blend_weights"],
        "n_trials_logged": len(trials),
    }
    write_json(out / "frozen_params.json", frozen)
    return frozen


def run(cfg: dict, check: bool = True) -> dict:
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(cfg)
    sd = split_dates(cfg)

    # Gate B binding: parameters frozen earlier in this output directory must belong to the
    # same config and spot data. Recalibration is deterministic, so it must also agree.
    prior_path = out / "frozen_params.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8")) if prior_path.exists() else None
    if prior and (prior.get("config_sha256") != cfg["_config_sha256"]
                  or prior.get("spot_sha256") != ds.files["spot"]["sha256"]):
        raise ConfigError(f"{prior_path} was frozen for a different config or spot file; use a new "
                          "output directory, or re-run `volarb calibrate` and approve it again")
    frozen = calibrate(cfg, ds, out)
    if prior and prior.get("ewma_lambda") != frozen["ewma_lambda"]:
        raise ConfigError("recalibration does not reproduce the frozen parameters")

    # --- screen ------------------------------------------------------------------------
    vd = ds.valuation_date
    fair = fair_vol_at(ds.spot, vd, frozen["ewma_lambda"], cfg)
    q, q_source = dividend_yield(ds, cfg, fair["spot"], vd)
    fair.update({"dividend_yield": q, "dividend_yield_source": q_source, "symbol": ds.symbol})
    write_json(out / "fair_vol.json", fair)
    quotes = quote_table(ds)
    universe = screen_universe(quotes, cfg, fair["spot"], vd)
    surface = fair_vol_surface(ds, universe, fair, cfg)
    scored, tickets, facts = run_scan(ds, quotes, surface, cfg)
    _csv(scored, out / "screen_universe.csv")
    _csv(tickets, out / "tickets.csv")
    facts.update({"quotes_n": int(len(quotes)), "two_sided_n": int(quotes["mid"].notna().sum()),
                  "filtered_n": int(len(universe)), "iv_unavailable_n": int(len(universe) - len(surface)),
                  "snapshot_time_utc": ds.snapshot_time.isoformat(), "valuation_date": fair["valuation_date"],
                  "synthetic_data": ds.synthetic, "duplicate_chain_rows": ds.duplicates})
    facts["outcome"] = scan_outcome(facts)
    if not surface.empty:
        facts["pricing_consistency_max_abs_vol_pts"] = {
            c: float(surface[c].abs().max()) for c in
            ("inversion_error_vol_pts", "binomial_iv_diff_vol_pts", "trinomial_iv_diff_vol_pts",
             "mc_iv_diff_vol_pts")}
        facts["american_premium_vol_pts"] = {
            "median": float(surface["american_iv_diff_vol_pts"].median()),
            "max": float(surface["american_iv_diff_vol_pts"].max())}
    write_json(out / "scan_facts.json", facts)

    # --- scenario simulation -------------------------------------------------------------
    ann = float(cfg["simulation"]["sharpe_annualization"])
    n_trials = int(cfg["statistics"]["n_trials_override"] or frozen["n_trials_logged"])
    scen_rows, per_ticket, jump = [], pd.DataFrame(), {}
    skipped = []
    if len(tickets):
        mkt = Market(ds, cfg, quotes, q)
        daily, skipped = run_scenarios(tickets, mkt, cfg, sd["test_end"])
        _csv(daily, out / "scenario_daily.csv")
        per_ticket = daily.groupby(["scenario", "ticket_id", "instrument", "side"], sort=False)[
            PNL_COLUMNS].sum().reset_index()
        _csv(per_ticket, out / "per_ticket.csv")
        for name in cfg["simulation"]["scenarios"]:
            pdly = portfolio_daily(daily, name)
            if pdly.empty:
                continue
            if name == "official":
                _csv(pdly.reset_index(), out / "portfolio_daily_official.csv")
            m = daily_metrics(pdly["net_usd"], ann)
            row = {"scenario": name, "tickets": int(daily.loc[daily["scenario"] == name, "ticket_id"].nunique()),
                   "days": int(len(pdly)), "rebalances": int(pdly["rebalances"].sum()),
                   "rolls": int(pdly["rolls"].sum())}
            for c in PNL_COLUMNS:
                row[c] = float(pdly[c].sum())
            row["net_at_zero_interest_usd"] = row["gross_usd"] + row["dividend_usd"] - row["costs_usd"]
            row["costs_pct_of_abs_gross"] = 100 * row["costs_usd"] / abs(row["gross_usd"]) if row["gross_usd"] else np.nan
            row.update({k: m.get(k) for k in ("sharpe_ann", "max_drawdown_usd", "var95_usd", "cvar95_usd",
                                              "skewness", "excess_kurtosis")})
            ds_ = deflated_sharpe(pdly["net_usd"], n_trials)
            row["deflated_sharpe_p"] = ds_["p_value"]
            scen_rows.append(row)
            if name == "official":
                jump, jf = jump_decomposition(ds.spot["Close"], pdly["net_usd"].rename(index=pd.Timestamp), cfg)
                jf["date"] = jf["date"].map(lambda d: pd.Timestamp(d).date().isoformat())
                _csv(jf, out / "jump_days.csv")
    sens = pd.DataFrame(scen_rows, columns=None if scen_rows else ["scenario", *PNL_COLUMNS])
    _csv(sens, out / "cost_sensitivity.csv")

    manifest = {
        "run_id": cfg["run_id"], "symbol": ds.symbol, "synthetic_data": ds.synthetic, "volarb_version": __version__, "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "config_file": Path(cfg["_config_path"]).name, "config_sha256": cfg["_config_sha256"],
        "snapshot_time_utc": ds.snapshot_time.isoformat(), "valuation_date": fair["valuation_date"],
        "time_split": {k: str(v.date()) for k, v in sd.items()}, "inputs": ds.files,
    }
    write_json(out / "data_manifest.json", manifest)

    vix_test = ds.vix[(ds.vix.index >= sd["test_start"]) & (ds.vix.index <= sd["test_end"])]
    iv_level = {"vix_snapshot": facts.get("vix_close"),
                "vix_test_mean": float(vix_test.mean()) if len(vix_test) else None}
    summary = {
        "run_id": cfg["run_id"], "synthetic_data": ds.synthetic, "fair_vol": fair, "ewma_lambda": frozen["ewma_lambda"],
        "iv_level": iv_level,
        "n_trials": n_trials, "scan": facts,
        "tickets": tickets["ticket_id"].tolist() if len(tickets) else [],
        "skipped_tickets": skipped,
        "scenarios": {r["scenario"]: r for r in scen_rows},
        "jump_decomposition": jump,
    }
    write_json(out / "summary.json", summary)

    if check:
        report = run_checks(cfg, out)
        summary["checks_passed"] = report["all_passed"]
        summary["checks"] = {k: report[k] for k in ("passed_n", "failed_n", "skipped_n", "unexpected_skips_n",
                                                     "complete")}
        summary["checks"]["skipped"] = [{"check": c["check"], "reason": c["detail"]}
                                        for c in report["checks"] if c["status"] == "SKIPPED"]
        write_json(out / "summary.json", summary)
    write_reports(cfg, out)
    if check and not summary["checks_passed"]:
        failed = [c["check"] for c in report["checks"]
                  if c["status"] == "FAIL" or (c["status"] == "SKIPPED" and not c.get("expected"))]
        raise CheckFailedError(f"independent checks failed: {failed} (see {out / 'checks.json'})")
    return summary


def scan_outcome(facts: dict) -> str:
    """One plain sentence saying the scan finished and what it found."""
    n, cands = facts.get("universe_n", 0), facts.get("candidate_n", 0)
    if not facts.get("filtered_n"):
        return (f"The scan finished: none of the {facts.get('quotes_n', 0)} contracts in the chain passed the "
                "liquidity, expiry and moneyness filters, so there is nothing to screen or replay.")
    if not n:
        return (f"The scan finished: {facts.get('filtered_n')} contracts passed the filters but none had an "
                "implied vol inside the no-arbitrage bounds, so there is nothing to screen or replay.")
    if not cands:
        return (f"We checked {n} contracts and none covered the estimated costs, so there are no tickets and "
                "no scenario replay. The scan finished normally.")
    return (f"We checked {n} contracts; {cands} had a vol gap larger than their estimated trading cost, "
            f"and {facts.get('tickets_n')} became tickets for the scenario replay.")


def _csv(df: pd.DataFrame, path: Path) -> None:
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].map(lambda t: t.isoformat() if pd.notna(t) else "")
    df.to_csv(path, index=False, float_format="%.12g")
