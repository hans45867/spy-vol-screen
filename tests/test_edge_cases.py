"""Edge cases a first-time user hits: no matches, a repeated input row, missing run files.

Each case must either finish and say what it found, or stop with a message that says how
to fix it. A check that could not run is reported as SKIPPED, never as PASS.
"""
import json
import shutil

import pandas as pd
import pytest

from conftest import EXAMPLE_CONFIG
from volarb.cli import main, run_summary_text
from volarb.config import load_config
from volarb.data import load_dataset
from volarb.errors import RequiredDataError
from volarb.pipeline import run

TOP = "SPY250620P00460000"   # ticket T001 of the example


def _config_with(tmp_path, extra: str):
    p = tmp_path / "cfg.yaml"
    text = EXAMPLE_CONFIG.read_text().replace("../examples/", str(EXAMPLE_CONFIG.parents[1] / "examples") + "/")
    p.write_text(text + "\n" + extra)
    return p


# --- a valid input with no matches -----------------------------------------------------

@pytest.fixture(scope="module")
def no_match_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("no_match")
    cfg_path = _config_with(tmp, "costs:\n  commission_per_contract_side: 5000\n")
    out = tmp / "out"
    code = main(["run", "--config", str(cfg_path), "--out", str(out)])
    return code, out


def test_no_match_finishes_and_says_so(no_match_run, capsys):
    code, out = no_match_run
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["tickets"] == [] and summary["scenarios"] == {}
    assert summary["scan"]["outcome"].startswith("We checked 25 contracts and none covered the estimated costs")
    note = (out / "analytical_note.md").read_text(encoding="utf-8")
    assert "none covered the estimated costs" in note
    assert (out / "arb_report.xlsx").stat().st_size > 0


def test_no_match_flags_the_checks_it_could_not_run(no_match_run):
    _, out = no_match_run
    checks = json.loads((out / "checks.json").read_text())
    skipped = [c for c in checks["checks"] if c["status"] == "SKIPPED"]
    assert len(skipped) == 5 and all(c["expected"] for c in skipped)
    assert all(c["check"].startswith(("R5", "R6", "R7", "R8")) for c in skipped)
    assert checks["all_passed"] and not checks["complete"]
    assert checks["passed_n"] == 7 and checks["skipped_n"] == 5
    text = run_summary_text(json.loads((out / "summary.json").read_text()), out)
    assert "7 passed, 0 failed, 5 skipped" in text
    assert "skipped R5, R6, R7, R8: no tickets" in text


# --- verifying a saved run with a missing file ------------------------------------------

def test_check_with_missing_replay_file_is_not_reported_as_success(example_run, tmp_path, capsys):
    cfg, out, _ = example_run
    copy = tmp_path / "run"
    shutil.copytree(out, copy)
    (copy / "scenario_daily.csv").unlink()
    code = main(["check", "--config", str(EXAMPLE_CONFIG), "--out", str(copy)])
    io = capsys.readouterr()
    assert code == 2
    assert io.out.count("SKIPPED") == 5 and "scenario_daily.csv missing" in io.out
    assert "7 passed, 0 failed, 5 skipped" in io.out
    assert "verification incomplete" in io.err
    checks = json.loads((copy / "checks.json").read_text())
    assert not checks["all_passed"] and checks["unexpected_skips_n"] == 5


def test_check_on_a_missing_run_folder_says_how_to_fix_it(tmp_path, capsys):
    code = main(["check", "--config", str(EXAMPLE_CONFIG), "--out", str(tmp_path / "nowhere")])
    assert code == 2
    assert "run `volarb run` first" in capsys.readouterr().err


def test_check_on_an_incomplete_run_folder_says_how_to_fix_it(example_run, tmp_path, capsys):
    _, out, _ = example_run
    copy = tmp_path / "run"
    shutil.copytree(out, copy)
    (copy / "fair_vol.json").unlink()
    code = main(["check", "--config", str(EXAMPLE_CONFIG), "--out", str(copy)])
    err = capsys.readouterr().err
    assert code == 2 and "fair_vol.json missing" in err and "Re-run `volarb run`" in err


def test_complete_run_reports_twelve_passes_and_no_skips(example_run):
    _, out, summary = example_run
    checks = json.loads((out / "checks.json").read_text())
    assert checks["complete"] and checks["passed_n"] == 12 and checks["skipped_n"] == 0
    assert summary["checks"]["skipped"] == []


# --- known answer: the same contract on lines 2 and 5 of the chain ----------------------

def _chain_with_top_on_lines_2_and_5(data_dir, change_bid=False):
    p = data_dir / "spy_option_chain.csv"
    df = pd.read_csv(p)
    top = df[df["contractSymbol"] == TOP]
    rest = df[df["contractSymbol"] != TOP]
    again = top.copy()
    if change_bid:
        again["bid"] = again["bid"] + 0.10
    pd.concat([top, rest.iloc[:2], again, rest.iloc[2:]]).to_csv(p, index=False)
    return len(df)


def test_repeated_contract_rows_both_appear_and_are_screened_once(example_data, tmp_path):
    n = _chain_with_top_on_lines_2_and_5(example_data)
    cfg = load_config(EXAMPLE_CONFIG, data_dir=example_data, output_dir=tmp_path / "out")
    ds = load_dataset(cfg)
    assert ds.duplicates == [{"contract": TOP, "csv_lines": [2, 5]}]
    assert len(ds.chain) == n
    summary = run(cfg)
    out = tmp_path / "out"
    assert summary["scan"]["duplicate_chain_rows"] == [{"contract": TOP, "csv_lines": [2, 5]}]
    uni = pd.read_csv(out / "screen_universe.csv")
    assert (uni["instrument"] == TOP).sum() == 1 and summary["scan"]["universe_n"] == 25
    assert summary["tickets"][0] == "T001" and summary["checks_passed"]
    note = (out / "analytical_note.md").read_text(encoding="utf-8")
    assert f"{TOP} appears on lines 2, 5" in note


def test_repeated_contract_with_different_quotes_stops_with_a_fix(example_data, tmp_path):
    _chain_with_top_on_lines_2_and_5(example_data, change_bid=True)
    cfg = load_config(EXAMPLE_CONFIG, data_dir=example_data, output_dir=tmp_path / "out")
    with pytest.raises(RequiredDataError, match=f"lists {TOP} on lines 2 and 5 with different quotes"):
        load_dataset(cfg)


# --- sample data is labelled --------------------------------------------------------------

def test_synthetic_data_is_labelled_in_the_reply_and_the_report(example_run):
    _, out, summary = example_run
    assert summary["synthetic_data"] is True
    assert run_summary_text(summary, out).startswith("SYNTHETIC SAMPLE DATA")
    note = (out / "analytical_note.md").read_text(encoding="utf-8")
    assert "SYNTHETIC SAMPLE DATA" in note.splitlines()[2]
    overview = pd.read_excel(out / "arb_report.xlsx", sheet_name="Overview")
    assert overview.iloc[0]["value"].startswith("SYNTHETIC SAMPLE DATA")


def test_note_explains_the_first_ticket_in_plain_english(example_run):
    _, out, _ = example_run
    note = (out / "analytical_note.md").read_text(encoding="utf-8")
    assert "**Why T001 made the list on synthetic data.**" in note
    assert "implies a volatility of 23.2%, against the fair-vol benchmark of 14.0%" in note
    assert "q-value is 0.43, far above 0.05" in note
    assert "tripling every trading cost turns the official net of 1,779.41 USD into -2,289.13 USD" in note
