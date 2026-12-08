# -*- coding: utf-8 -*-
"""Reviewer check 4b (independent): n_trials.log authenticity.
- pricing lines: config_sha256 = sha256(scripts/calibrate_pricing_models.py)[:12]
  -> recompute the script hash directly and compare.
- vol estimator lines: config_sha256 = sha256(json{"asset","estimator","params"},
  sort_keys=True)[:12]; params are deterministic constants for
  close_to_close/parkinson/garman_klass (window 21) and yang_zhang (window 21, k 0.34)
  -> reconstruct from code facts only and compare.
- ewma lambda / garch params require refit on TRAIN raw spot -> verified separately
  via refit (see reviewer_recompute, phase 2). Here we check the constant subset.
Independence: only raw payloads + script files are used; no upstream intermediates.
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import hashlib
import json
import os

PROJ = PROJECT_ROOT
RUN = os.path.join(PROJ, "runs", "volarb_20261118")
NLOG = os.path.join(RUN, "n_trials.log")


def cfg_hash(asset, estimator, params):
    cfg = json.dumps({"asset": asset, "estimator": estimator, "params": params}, sort_keys=True)
    return hashlib.sha256(cfg.encode("utf-8")).hexdigest()[:12]


script_sha = hashlib.sha256(
    open(os.path.join(PROJ, "scripts", "calibrate_pricing_models.py"), "rb").read()).hexdigest()
print("calibrate_pricing_models.py sha256 =", script_sha)
print("pricing lines should carry prefix  ", script_sha[:12])

lines = [l for l in open(NLOG, encoding="utf-8") if l.strip()]
total = 0
ok_p = ok_v = 0
mism = []
for l in lines:
    if "n_trials_total" in l:
        continue
    total += 1
    toks = {t.split("=", 1)[0]: t.split("=", 1)[1] for t in l.split() if "=" in t}
    ti = toks["trial_index"]
    rec = toks["config_sha256"]
    if "model=" in l:  # pricing line
        expected = script_sha[:12]
        good = rec == expected
        ok_p += good
        if not good:
            mism.append((ti, "pricing", rec, expected))
    else:  # vol estimator line
        asset, est = toks["asset"], toks["estimator"]
        if est in ("close_to_close", "parkinson", "garman_klass"):
            params = {"window": 21}
        elif est == "yang_zhang":
            params = {"window": 21, "k": 0.34}
        else:  # ewma (lambda refit) / garch (refit) -> skip in this phase
            continue
        expected = cfg_hash(asset, est, params)
        good = rec == expected
        ok_v += good
        if not good:
            mism.append((ti, est, rec, expected))

print(f"\nchecked n_trials lines: {total} (excl. n_trials_total)")
print(f"pricing(script-prefix) OK: {ok_p}")
print(f"vol constant-param     OK: {ok_v} (ewma/garch refit deferred to recompute phase)")
print(f"mismatches: {mism if mism else 'NONE'}")
assert not mism, "config hash mismatch found"
print("AUTHENTICITY SAMPLE PASS")