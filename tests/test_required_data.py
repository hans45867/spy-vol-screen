"""A run must stop with a clear error, and exit code 2, when essential BTC data is missing."""
import json

import pandas as pd
import pytest
import requests

from conftest import EXAMPLE_CONFIG
from volarb import fetch
from volarb.cli import main
from volarb.config import load_config
from volarb.data import load_dataset
from volarb.errors import RequiredDataError


def cfg_for(data_dir, tmp_path):
    return load_config(EXAMPLE_CONFIG, data_dir=data_dir, output_dir=tmp_path / "out")


def test_complete_example_data_loads(example_data, tmp_path):
    ds = load_dataset(cfg_for(example_data, tmp_path))
    assert len(ds.book) > 0 and not ds.spot.empty


def test_missing_btc_spot_file(example_data, tmp_path):
    (example_data / "btc_spot.csv").unlink()
    with pytest.raises(RequiredDataError, match="required input 'btc_spot' not found"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_cli_exits_with_code_2_and_says_why(example_data, tmp_path, capsys):
    (example_data / "deribit_book_summary.json").unlink()
    code = main(["run", "--config", str(EXAMPLE_CONFIG), "--data-dir", str(example_data),
                 "--out", str(tmp_path / "out")])
    assert code == 2
    assert "required input 'book_summary' not found" in capsys.readouterr().err
    assert not (tmp_path / "out" / "tickets.csv").exists()


def test_empty_option_book(example_data, tmp_path):
    (example_data / "deribit_book_summary.json").write_text(json.dumps({"result": []}))
    with pytest.raises(RequiredDataError, match="contains no Deribit rows"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_option_book_without_btc_mark_iv(example_data, tmp_path):
    p = example_data / "deribit_book_summary.json"
    rows = json.loads(p.read_text())["result"]
    for r in rows:
        r["mark_iv"] = None
    p.write_text(json.dumps({"result": rows}))
    with pytest.raises(RequiredDataError, match="no BTC option rows with mark_iv"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_spot_history_ends_before_test_end(example_data, tmp_path):
    p = example_data / "btc_spot.csv"
    df = pd.read_csv(p)
    df[df["Date"] < "2024-12-01"].to_csv(p, index=False)
    with pytest.raises(RequiredDataError, match="before test_end"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_spot_history_starts_after_train_start(example_data, tmp_path):
    p = example_data / "btc_spot.csv"
    df = pd.read_csv(p)
    df[df["Date"] >= "2021-03-01"].to_csv(p, index=False)
    with pytest.raises(RequiredDataError, match="after train_start"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_gap_in_spot_closes_is_not_filled(example_data, tmp_path):
    p = example_data / "btc_spot.csv"
    df = pd.read_csv(p)
    df.loc[500, "Close"] = None
    df.to_csv(p, index=False)
    with pytest.raises(RequiredDataError, match="refusing to fill"):
        load_dataset(cfg_for(example_data, tmp_path))


def test_unknown_snapshot_time(example_data, tmp_path):
    (example_data / "snapshot_meta.json").unlink()
    with pytest.raises(RequiredDataError, match="snapshot time unknown"):
        load_dataset(cfg_for(example_data, tmp_path))


class _DownSession(requests.Session):
    def get(self, *a, **k):
        raise requests.ConnectionError("network unreachable")


class _EmptyDeribit(requests.Session):
    def get(self, *a, **k):
        r = requests.Response()
        r.status_code = 200
        r._content = b'{"result": []}'
        return r


@pytest.mark.parametrize("session", [_DownSession, _EmptyDeribit])
def test_fetch_fails_loudly_when_deribit_is_unavailable(session, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    cfg = load_config(EXAMPLE_CONFIG, data_dir=tmp_path / "live", output_dir=tmp_path / "out")
    with pytest.raises(RequiredDataError, match="Deribit get_book_summary_by_currency"):
        fetch.fetch_all(cfg, tmp_path / "live", session=session())
    assert not (tmp_path / "live" / "snapshot_meta.json").exists()
