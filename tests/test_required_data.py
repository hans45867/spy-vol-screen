"""A run must stop with a clear error, and exit code 2, when essential data is missing."""
import pandas as pd
import pytest

from conftest import EXAMPLE_CONFIG
from volarb import fetch
from volarb.cli import main
from volarb.config import load_config
from volarb.data import load_dataset, parse_contract
from volarb.errors import ConfigError, RequiredDataError


def cfg_for(data_dir, tmp_path):
    return load_config(EXAMPLE_CONFIG, data_dir=data_dir, output_dir=tmp_path / "out")


def test_complete_example_data_loads(example_data, tmp_path):
    ds = load_dataset(cfg_for(example_data, tmp_path))
    assert len(ds.chain) > 0 and not ds.spot.empty and len(ds.dividends) > 0
    assert ds.symbol == "SPY"


def test_occ_symbol_parsing():
    p = parse_contract("SPY250620P00462500")
    assert p == {"root": "SPY", "strike": 462.5, "option_type": "put", "expiry": pd.Timestamp("2025-06-20")}
    with pytest.raises(ValueError):
        parse_contract("BTC-27DEC24-100000-C")


@pytest.mark.parametrize("name,key", [("spy_spot.csv", "spot"), ("spy_dividends.csv", "dividends"),
                                      ("vix.csv", "vix"), ("fred_DGS3MO.csv", "rate_3m")])
def test_missing_input_file(example_data, tmp_path, name, key):
    (example_data / name).unlink()
    with pytest.raises(RequiredDataError, match=f"required input '{key}' not found"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_cli_exits_with_code_2_and_says_why(example_data, tmp_path, capsys):
    (example_data / "spy_option_chain.csv").unlink()
    code = main(["run", "--config", str(EXAMPLE_CONFIG), "--data-dir", str(example_data),
                 "--out", str(tmp_path / "out")])
    assert code == 2
    assert "required input 'option_chain' not found" in capsys.readouterr().err
    assert not (tmp_path / "out" / "tickets.csv").exists()


def test_empty_option_chain(example_data, tmp_path):
    p = example_data / "spy_option_chain.csv"
    p.write_text(p.read_text().splitlines()[0] + "\n")          # header only
    with pytest.raises(RequiredDataError, match="contains no option rows"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_option_chain_for_another_underlying(example_data, tmp_path):
    p = example_data / "spy_option_chain.csv"
    df = pd.read_csv(p)
    df["contractSymbol"] = df["contractSymbol"].str.replace("SPY", "QQQ", n=1)
    df.to_csv(p, index=False)
    with pytest.raises(RequiredDataError, match="has no SPY contracts"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_option_chain_without_two_sided_quotes(example_data, tmp_path):
    p = example_data / "spy_option_chain.csv"
    df = pd.read_csv(p)
    df["bid"] = 0.0                                              # what Yahoo shows after the close
    df.to_csv(p, index=False)
    with pytest.raises(RequiredDataError, match="no SPY rows with a two-sided quote"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_spot_history_ends_before_test_end(example_data, tmp_path):
    p = example_data / "spy_spot.csv"
    df = pd.read_csv(p)
    df[df["Date"] < "2024-12-01"].to_csv(p, index=False)
    with pytest.raises(RequiredDataError, match="before test_end"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_spot_history_starts_after_train_start(example_data, tmp_path):
    p = example_data / "spy_spot.csv"
    df = pd.read_csv(p)
    df[df["Date"] >= "2019-03-01"].to_csv(p, index=False)
    with pytest.raises(RequiredDataError, match="after train_start"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_gap_in_spot_closes_is_not_filled(example_data, tmp_path):
    p = example_data / "spy_spot.csv"
    df = pd.read_csv(p)
    df.loc[500, "Close"] = None
    df.to_csv(p, index=False)
    with pytest.raises(RequiredDataError, match="refusing to fill"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_missing_weeks_of_spot_history_are_not_filled(example_data, tmp_path):
    p = example_data / "spy_spot.csv"
    df = pd.read_csv(p)
    df.drop(index=range(600, 615)).to_csv(p, index=False)       # three trading weeks gone
    with pytest.raises(RequiredDataError, match="gap of"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_unknown_snapshot_time(example_data, tmp_path):
    (example_data / "snapshot_meta.json").unlink()
    with pytest.raises(RequiredDataError, match="snapshot time unknown"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_bad_scan_filters_are_a_config_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(EXAMPLE_CONFIG.read_text() + "\nscan: {moneyness_min: 1.2, moneyness_max: 0.8}\n")
    with pytest.raises(ConfigError, match="moneyness"):
        load_config(bad)


def _down(*a, **k):
    raise ConnectionError("network unreachable")


def _empty(*a, **k):
    raise ValueError("yfinance returned an empty SPY option chain")


@pytest.mark.parametrize("failure", [_down, _empty])
def test_fetch_fails_loudly_when_the_option_chain_is_unavailable(failure, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch, "_yahoo_option_chain", failure)
    cfg = load_config(EXAMPLE_CONFIG, data_dir=tmp_path / "live", output_dir=tmp_path / "out")
    with pytest.raises(RequiredDataError, match="Yahoo Finance SPY option chain"):
        fetch.fetch_all(cfg, tmp_path / "live")
    assert not (tmp_path / "live" / "snapshot_meta.json").exists()
