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
    ap = argparse.ArgumentParser(prog="volarb", description="BTC option volatility screen, cost "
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
            off = s["scenarios"].get("official", {})
            print(f"run {s['run_id']}: {s['scan']['universe_n']} screened, {len(s['tickets'])} tickets, "
                  f"official scenario net {off.get('net_usd', float('nan')):,.2f} USD, "
                  f"checks passed: {s.get('checks_passed')}")
            print(f"outputs: {cfg['output_dir']}")
        elif args.cmd == "check":
            from .errors import CheckFailedError
            from .recompute import run_checks

            rep = run_checks(cfg, Path(cfg["output_dir"]))
            for c in rep["checks"]:
                print(f"{c['status']}  {c['check']}  (max diff {c['max_abs_diff']:.2e})")
            if not rep["all_passed"]:
                raise CheckFailedError("one or more independent checks failed")
    except VolarbError as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return exc.exit_code
    return 0


if __name__ == "__main__":
    sys.exit(main())
