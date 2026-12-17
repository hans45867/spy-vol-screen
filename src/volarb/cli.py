"""Command line: `volarb fetch | calibrate | run | check`.

Exit codes: 0 success, 2 required data missing or unusable, 3 an independent check
failed, 4 configuration error, 1 anything else.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .errors import VolarbError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="volarb", description="SPY option volatility screen, cost "
                                 "sensitivity and scenario simulation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in (("fetch", "download live inputs into a data directory"),
                        ("calibrate", "fit and select estimators on train/validation only"),
                        ("run", "calibrate, screen, simulate, check and report"),
                        ("check", "re-run the independent checks on an existing output directory")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", required=True, help="YAML config file")
        p.add_argument("--data-dir", help="input directory (overrides the config)")
        p.add_argument("--out", help="output directory (overrides the config)")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config, data_dir=args.data_dir, output_dir=args.out)
        if args.cmd == "fetch":
            from .fetch import fetch_all

            res = fetch_all(cfg, cfg["data"]["dir"])
            print(f"fetched {len(res['entries'])} files into {cfg['data']['dir']} "
                  f"(snapshot {res['snapshot_time_utc']})")
        elif args.cmd == "calibrate":
            from .data import load_dataset
            from .pipeline import calibrate

            out = Path(cfg["output_dir"])
            out.mkdir(parents=True, exist_ok=True)
            frozen = calibrate(cfg, load_dataset(cfg), out)
            print(json.dumps(frozen, indent=2))
        elif args.cmd == "run":
            from .pipeline import run

            s = run(cfg)
            print(run_summary_text(s, cfg["output_dir"]))
        elif args.cmd == "check":
            from .errors import CheckFailedError
            from .recompute import run_checks

            from .errors import RequiredDataError

            rep = run_checks(cfg, Path(cfg["output_dir"]))
            for c in rep["checks"]:
                if c["status"] == "SKIPPED":
                    print(f"SKIPPED  {c['check']}  ({c['detail']})")
                else:
                    print(f"{c['status']}  {c['check']}  (max diff {c['max_abs_diff']:.2e})")
            print(f"{rep['passed_n']} passed, {rep['failed_n']} failed, {rep['skipped_n']} skipped")
            if rep["failed_n"]:
                raise CheckFailedError("one or more independent checks failed")
            if rep["unexpected_skips_n"]:
                raise RequiredDataError(f"verification incomplete: {rep['unexpected_skips_n']} checks could not "
                                        "run because output files are missing (see SKIPPED lines above)")
    except VolarbError as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return exc.exit_code
    return 0


SCENARIO_LABELS = {"official": "official", "frictionless": "frictionless", "cost_stress_3x": "3x costs",
                   "weekly_hedge": "weekly hedge"}


def run_summary_text(s: dict, out_dir) -> str:
    """The few lines a person sees after `volarb run`: data label, outcome, scenarios, checks."""
    sc, lines = s["scan"], []
    if s.get("synthetic_data"):
        lines.append("SYNTHETIC SAMPLE DATA: invented prices, not real market results.")
    lines.append(f"run {s['run_id']}: {sc.get('outcome')}")
    if sc.get("universe_n"):
        lines.append(f"Significant after Benjamini-Hochberg at {sc.get('fdr_alpha', 0.05):g}: "
                     f"{sc.get('fdr_significant_n', 0)} of {sc['universe_n']} (smallest q "
                     f"{sc.get('min_q', float('nan')):.2f}).")
    if s["scenarios"]:
        parts = [f"{SCENARIO_LABELS.get(k, k)} {v['net_usd']:,.2f}" for k, v in s["scenarios"].items()]
        lines.append("Scenario net USD: " + " | ".join(parts))
    ck = s.get("checks")
    if ck:
        lines.append(f"Independent checks: {ck['passed_n']} passed, {ck['failed_n']} failed, "
                     f"{ck['skipped_n']} skipped")
        by_reason = {}
        for k in ck.get("skipped", []):
            by_reason.setdefault(k["reason"], []).append(k["check"].split(" ")[0])
        for reason, names in by_reason.items():
            lines.append(f"  skipped {', '.join(dict.fromkeys(names))}: {reason}")
    lines.append(f"outputs: {out_dir}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
