"""Run volarb straight from the skill folder, without `pip install -e .`.

    python scripts/volarb_cli.py run --config config/example_synthetic.yaml

Only the packages in requirements.txt need to be installed. Paths in a config are
relative to the config file, so this works from any working directory.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volarb.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
