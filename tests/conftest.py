import shutil
from pathlib import Path

import pytest

from volarb.config import load_config
from volarb.pipeline import run

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = ROOT / "config" / "example_synthetic.yaml"
EXAMPLE_DATA = ROOT / "examples" / "synthetic" / "data"


@pytest.fixture
def example_data(tmp_path):
    """A private, writable copy of the synthetic dataset."""
    d = tmp_path / "data"
    shutil.copytree(EXAMPLE_DATA, d)
    return d


@pytest.fixture(scope="session")
def example_run(tmp_path_factory):
    """One full run of the example, shared by the tests that inspect its outputs."""
    out = tmp_path_factory.mktemp("example_run")
    cfg = load_config(EXAMPLE_CONFIG, output_dir=out)
    summary = run(cfg)
    return cfg, out, summary
