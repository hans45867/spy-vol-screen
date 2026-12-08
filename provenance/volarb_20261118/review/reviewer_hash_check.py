# -*- coding: utf-8 -*-
"""Reviewer independent hash verification (metadata-level integrity only):
1) config.yaml sha256 vs Gate A recorded hash
2) dataset fingerprint recomputed from sorted concatenation of per-payload sha256
3) output written to reviewer_hash_check_result.txt
NOTE: hashing for integrity only; no evaluation reads of test-window content here.
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import hashlib
import glob
import os
import sys

PROJ = PROJECT_ROOT
RUN = os.path.join(PROJ, "runs", "volarb_20261118")

lines = []
def log(s):
    lines.append(str(s))
    print(str(s))

try:
    cfg_path = os.path.join(PROJ, "config.yaml")
    cfg = open(cfg_path, "rb").read()
    log("config.yaml sha256 = " + hashlib.sha256(cfg).hexdigest())
    log("gate_a recorded    = e5eaf8885b7243ef0b506f6ea629c2dd9f6ce65c69734547e7c310bbd9397782")

    raw_dir = os.path.join(RUN, "raw")
    raw = sorted(glob.glob(os.path.join(raw_dir, "*")))
    hashes = []
    for f in raw:
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        hashes.append(h)
        log("payload %s -> %s" % (os.path.basename(f), h))
    hashes.sort()
    fp = hashlib.sha256("".join(hashes).encode("utf-8")).hexdigest()
    log("n_payloads = %d" % len(raw))
    log("recomputed fp = " + fp)
    recorded = open(os.path.join(RUN, "dataset.fingerprint"), "r").read().strip()
    log("dataset.fingerprint file = " + recorded)
    log("FINGERPRINT_MATCH = %s" % (fp == recorded))

    # cross-check each payload hash against data_fetch_log.jsonl
    import json
    log("")
    log("=== per-payload hash vs fetch log ===")
    fetch_rows = []
    with open(os.path.join(RUN, "data_fetch_log.jsonl"), encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                fetch_rows.append(json.loads(ln))
            except Exception:
                pass
    log_hashes = {}
    for r in fetch_rows:
        if r.get("sha256") and r.get("raw_file"):
            log_hashes[os.path.basename(r["raw_file"])] = r["sha256"]
    mismatch = 0
    matched = 0
    not_in_log = 0
    for f in raw:
        b = os.path.basename(f)
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        if b in log_hashes:
            if log_hashes[b] == h:
                matched += 1
            else:
                mismatch += 1
                log("MISMATCH %s: on-disk %s vs log %s" % (b, h, log_hashes[b]))
        else:
            not_in_log += 1
            log("NOT-IN-LOG %s: %s" % (b, h))
    log("matched=%d mismatch=%d not_in_log=%d" % (matched, mismatch, not_in_log))
except Exception as e:
    log("ERROR: %r" % e)
    import traceback
    traceback.print_exc()

out = os.path.join(RUN, "artifacts", "reviewer_hash_check_result.txt")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("wrote", out)