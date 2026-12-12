"""The reproducible example: one complete scan, scenario simulation and report."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import EXAMPLE_CONFIG, EXAMPLE_DATA, ROOT
from volarb.config import load_config
from volarb.data import load_dataset
from volarb.report import iv_level_sentence, jump_sentence
from volarb.simulate import jump_decomposition
from volarb.vol_estimators import evaluate_estimators

EXPECTED = ROOT / "examples" / "synthetic" / "expected" / "key_numbers.json"


def key_numbers(summary: dict) -> dict:
    """The numbers a reader should see when running the example (also the golden file)."""
    sc = summary["scan"]
    return {
        "fair_vol": summary["fair_vol"]["fair_vol"],
        "dividend_yield": summary["fair_vol"]["dividend_yield"],
        "ewma_lambda": summary["ewma_lambda"],
        "universe_n": sc["universe_n"], "material_n": sc["material_n"],
        "fdr_significant_n": sc["fdr_significant_n"], "candidate_n": sc["candidate_n"],
        "tickets_n": sc["tickets_n"],
        "short_vol_n": sc["short_vol_n"], "long_vol_n": sc["long_vol_n"],
        "tickets": summary["tickets"],
        "scenarios": {k: {c: v[c] for c in ("rebalances", "rolls", "gross_usd", "dividend_usd", "interest_usd",
                                            "costs_usd", "net_usd")}
                      for k, v in summary["scenarios"].items()},
        "jump_sum_usd": summary["jump_decomposition"]["jump_sum_usd"],
        "non_jump_sum_usd": summary["jump_decomposition"]["non_jump_sum_usd"],
    }


def _close(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, float):
        assert a == pytest.approx(b, rel=1e-7, abs=1e-6), path
    else:
        assert a == b, path


def test_example_matches_the_expected_numbers(example_run):
    _, _, summary = example_run
    _close(key_numbers(summary), json.loads(EXPECTED.read_text()))


def test_example_writes_every_output_and_all_checks_pass(example_run):
    _, out, summary = example_run
    for f in ["arb_report.xlsx", "analytical_note.md", "tickets.csv", "screen_universe.csv",
              "cost_sensitivity.csv", "scenario_daily.csv", "jump_days.csv", "checks.json",
              "data_manifest.json", "frozen_params.json", "estimators.csv", "n_trials.log"]:
        assert (out / f).stat().st_size > 0, f
    checks = json.loads((out / "checks.json").read_text())
    assert checks["all_passed"], [c for c in checks["checks"] if c["status"] != "PASS"]
    assert summary["checks_passed"]
    sheets = pd.ExcelFile(out / "arb_report.xlsx").sheet_names
    assert {"Tickets", "Cost_Sensitivity", "Jump_Decomposition", "Independent_Checks"} <= set(sheets)


def test_note_calls_it_a_scenario_simulation(example_run):
    _, out, _ = example_run
    note = (out / "analytical_note.md").read_text(encoding="utf-8")
    assert "scenario simulation" in note
    assert "not a causal historical backtest" in note
    assert "numerical consistency checks" in note
    assert "SPY" in note and "BTC" not in note and "Deribit" not in note


def test_screen_keeps_only_out_of_the_money_contracts(example_run):
    _, out, _ = example_run
    u = pd.read_csv(out / "screen_universe.csv")
    calls, puts = u[u["option_type"] == "call"], u[u["option_type"] == "put"]
    assert (calls["strike"] >= calls["spot"]).all() and (puts["strike"] <= puts["spot"]).all()
    assert len(calls) and len(puts)


def test_jump_and_non_jump_days_add_up(example_run):
    _, out, summary = example_run
    j = summary["jump_decomposition"]
    assert j["jump_sum_usd"] + j["non_jump_sum_usd"] == pytest.approx(j["total_usd"], abs=1e-6)
    daily = pd.read_csv(out / "portfolio_daily_official.csv")
    jd = set(pd.read_csv(out / "jump_days.csv")["date"])
    nj = daily.loc[~daily["date"].isin(jd), "net_usd"]
    assert j["non_jump_mean_usd"] == pytest.approx(nj.mean())
    assert j["jump_days"] + j["non_jump_days"] == len(daily)


def test_jump_wording_follows_the_signs():
    base = {"jump_days": 3, "non_jump_days": 10, "jump_days_positive": 0, "jump_days_negative": 3,
            "non_jump_mean_usd": 1.0, "total_usd": 0.0}
    assert "Losses are concentrated on jump days" in jump_sentence({**base, "jump_sum_usd": -5.0,
                                                                    "non_jump_sum_usd": 2.0})
    assert "Jump days were profitable" in jump_sentence({**base, "jump_sum_usd": 5.0, "non_jump_sum_usd": -8.0})


def test_iv_level_wording_follows_the_numbers():
    assert "overstates" in iv_level_sentence({"vix_snapshot": 25.0, "vix_test_mean": 16.0}, 20, 5)
    assert "understates what the" in iv_level_sentence({"vix_snapshot": 13.0, "vix_test_mean": 18.0}, 20, 5)
    assert "less distorting" in iv_level_sentence({"vix_snapshot": 17.0, "vix_test_mean": 17.5}, 20, 5)


def test_jump_decomposition_on_known_data():
    days = pd.date_range("2024-01-01", periods=60)
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, 60))), index=days)  # SPY-like noise
    close.iloc[40:] *= 1.2                                   # one 20% jump on day 40
    pnl = pd.Series(1.0, index=days)
    pnl.iloc[40] = -50.0
    cfg = load_config(EXAMPLE_CONFIG)
    s, jf = jump_decomposition(close, pnl, cfg)
    assert s["jump_days"] == 1 and jf["date"].iloc[0] == days[40]
    assert s["jump_sum_usd"] == -50.0 and s["non_jump_mean_usd"] == 1.0


def test_calibration_never_reads_the_test_window(tmp_path):
    cfg = load_config(EXAMPLE_CONFIG, output_dir=tmp_path)
    ds = load_dataset(cfg)
    rows_a, lam_a, _ = evaluate_estimators(ds.spot, cfg)
    scrambled = ds.spot.copy()
    after = scrambled.index >= pd.Timestamp(cfg["time_split"]["test_start"])
    scrambled.loc[after, ["Open", "High", "Low", "Close"]] *= 3.0
    rows_b, lam_b, _ = evaluate_estimators(scrambled, cfg)
    assert lam_a == lam_b
    pd.testing.assert_frame_equal(pd.DataFrame(rows_a), pd.DataFrame(rows_b))


def test_run_is_deterministic(example_run, tmp_path):
    cfg, _, first = example_run
    from volarb.pipeline import run

    second = run(load_config(EXAMPLE_CONFIG, output_dir=tmp_path))
    assert key_numbers(first) == key_numbers(second)


def test_frozen_parameters_are_bound_to_their_config(example_run, tmp_path):
    from volarb.errors import ConfigError
    from volarb.pipeline import run

    _, out, _ = example_run
    other = tmp_path / "other.yaml"
    other.write_text(EXAMPLE_CONFIG.read_text() + "\n# a different config\n")
    cfg = load_config(other, data_dir=EXAMPLE_DATA, output_dir=out)
    with pytest.raises(ConfigError, match="frozen for a different config"):
        run(cfg)


def test_generator_reproduces_the_committed_data(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "examples" / "synthetic" / "make_synthetic_data.py"),
                    "--out", str(tmp_path)], check=True, capture_output=True)
    for f in sorted(p.name for p in EXAMPLE_DATA.iterdir()):
        a, b = (EXAMPLE_DATA / f).read_text(), (tmp_path / f).read_text()
        if f.endswith(".csv"):
            x, y = pd.read_csv(EXAMPLE_DATA / f), pd.read_csv(tmp_path / f)
            pd.testing.assert_frame_equal(x, y, rtol=1e-12)
        else:
            assert json.loads(a) == json.loads(b), f
