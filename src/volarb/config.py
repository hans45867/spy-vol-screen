"""Configuration loading.

Every path in a config file is resolved relative to the directory of that config file,
so a checkout works from any location. Paths given on the command line are resolved
relative to the current working directory.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pandas as pd
import yaml

from .errors import ConfigError

DEFAULTS: dict = {
    "run_id": "volarb_run",
    "output_dir": "runs/volarb_run",
    "underlying": {
        "symbol": "SPY",
        # Shares per listed option contract.
        "contract_multiplier": 100,
        # Continuous dividend yield used in option pricing. null -> trailing 12-month cash
        # dividends / spot at the valuation date, computed from the dividends file.
        "dividend_yield": None,
    },
    "data": {
        "dir": "data",
        "files": {
            "spot": "yf_SPY.csv",
            "dividends": "yf_SPY_dividends.csv",
            "vix": "yf_VIX.csv",
            "rate_3m": "fred_DGS3MO.csv",
            "rate_1y": "fred_DGS1.csv",
            "option_chain": "yf_SPY_option_chain.csv",
        },
        # UTC time the option chain was captured. null -> read snapshot_meta.json.
        "snapshot_time_utc": None,
        # Spot history may start at most this many days after train_start.
        "max_start_gap_days": 7,
    },
    "time_split": {
        "train_start": "2015-01-01",
        "train_end": "2019-12-31",
        "validation_start": "2020-01-01",
        "validation_end": "2022-12-31",
        "test_start": "2025-06-02",
        "test_end": "2026-12-04",
    },
    "volatility": {
        "window": 21,
        "yang_zhang_k": 0.34,
        # Trading days used to annualize daily volatility. SPY trades about 252 days a year,
        # so this matches the data; option time to expiry uses calendar days / 365.
        "annualization_days": 252,
        "ewma_lambda_grid": {"start": 0.85, "stop": 0.995, "step": 0.005},
        "candidates": ["close_to_close", "parkinson", "garman_klass", "yang_zhang", "ewma", "garch"],
        "blend_weights": {"ewma": 0.5, "yang_zhang": 0.5},
    },
    "pricing_checks": {"binomial_steps": 250, "trinomial_steps": 250, "mc_paths": 5000, "seed": 20261118},
    "scan": {
        "quote_age_max_hours": 24.0,
        "max_spread_pct_of_mid": 0.15,
        "min_open_interest": 500.0,
        "min_volume": 100.0,
        "min_days_to_expiry": 7,
        "max_days_to_expiry": 400,
        "moneyness_min": 0.80,          # strike / spot
        "moneyness_max": 1.20,
        # Keep out-of-the-money contracts only (calls with K >= S, puts with K <= S): the
        # early-exercise premium of in-the-money American options distorts a European IV.
        "otm_only": True,
        "divergence_z_threshold": 2.0,
        "min_abs_divergence_vol_pts": 3.0,
        "fdr_alpha": 0.05,
        "size_contracts": 1,
        # Only the top-ranked candidates become tickets for the scenario simulation.
        "max_tickets": 25,
        "delta_bucket_edges": [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0],
    },
    "costs": {
        "vix_stress_threshold": 25.0,
        "spread_pctile_stress_threshold": 90.0,
        # Share of the quoted bid-ask spread paid per round trip (half on entry, half on exit).
        "option_spread_fraction": {"normal": 0.5, "stress": 1.0},
        "hedge_bps_one_way": {"normal": 1.0, "stress": 3.0},
        "commission_per_contract_side": 0.65,
        # Annual fee on the notional of a short share hedge.
        "borrow_bps_annual": 30.0,
        "impact": {"base_bps": 10.0, "exponent": 0.6, "adv_threshold": 0.05,
                   "stress_multiplier": 3.0, "adv_window": 21},
    },
    "simulation": {
        "days_per_year": 365.0,
        "sharpe_annualization": 252.0,
        "jump": {"window": 21, "sigma_multiple": 2.0, "min_abs_return": 0.02},
        "scenarios": {
            "official": {},
            "frictionless": {"zero_costs": True},
            "cost_stress_3x": {"cost_multiplier": 3.0},
            "weekly_hedge": {"hedge_every_n": 5},
        },
    },
    "statistics": {
        # null -> number of validation evaluations logged by this run.
        "n_trials_override": None,
    },
    "checks": {"tolerance": 1e-6},
}


def _deep_merge(base: dict, over: dict) -> dict:
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict) and k != "scenarios":
            _deep_merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _resolve(base: Path, p) -> str:
    p = Path(str(p)).expanduser()
    return str((p if p.is_absolute() else base / p).resolve())


def load_config(path, data_dir=None, output_dir=None) -> dict:
    """Load a YAML config, apply defaults and resolve paths.

    data_dir / output_dir override the config file's values and are resolved
    against the current working directory.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    raw = path.read_bytes()
    try:
        user = yaml.safe_load(raw) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"cannot parse {path}: {exc}") from exc
    cfg = _deep_merge(copy.deepcopy(DEFAULTS), user)
    base = path.resolve().parent
    cfg["_config_path"] = str(path.resolve())
    cfg["_config_sha256"] = hashlib.sha256(raw).hexdigest()
    cfg["data"]["dir"] = str(Path(data_dir).resolve()) if data_dir else _resolve(base, cfg["data"]["dir"])
    cfg["output_dir"] = str(Path(output_dir).resolve()) if output_dir else _resolve(base, cfg["output_dir"])
    _validate(cfg)
    return cfg


def split_dates(cfg: dict) -> dict:
    """time_split as normalized naive pandas Timestamps."""
    return {k: pd.Timestamp(str(v)).normalize() for k, v in cfg["time_split"].items()}


def _validate(cfg: dict) -> None:
    ts = cfg["time_split"]
    keys = ["train_start", "train_end", "validation_start", "validation_end", "test_start", "test_end"]
    missing = [k for k in keys if ts.get(k) in (None, "")]
    if missing:
        raise ConfigError(f"time_split is missing {missing}")
    try:
        d = split_dates(cfg)
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"time_split has an unparseable date: {exc}") from exc
    order = [d[k] for k in keys]
    if not (order[0] < order[1] < order[2] <= order[3] < order[4] <= order[5]):
        raise ConfigError("time_split must satisfy train_start < train_end < validation_start "
                          "<= validation_end < test_start <= test_end")
    w = cfg["volatility"]["blend_weights"]
    if set(w) != {"ewma", "yang_zhang"} or abs(sum(float(x) for x in w.values()) - 1.0) > 1e-9:
        raise ConfigError("volatility.blend_weights must give ewma and yang_zhang weights summing to 1")
    if float(cfg["volatility"]["annualization_days"]) <= 0:
        raise ConfigError("volatility.annualization_days must be positive")
    if int(cfg["underlying"]["contract_multiplier"]) <= 0:
        raise ConfigError("underlying.contract_multiplier must be positive")
    if not str(cfg["underlying"].get("symbol") or "").isalpha():
        raise ConfigError("underlying.symbol must be a ticker such as SPY")
    sc = cfg["scan"]
    if not (0 < float(sc["moneyness_min"]) < float(sc["moneyness_max"])):
        raise ConfigError("scan.moneyness_min must be positive and below scan.moneyness_max")
    if not (0 <= int(sc["min_days_to_expiry"]) < int(sc["max_days_to_expiry"])):
        raise ConfigError("scan.min_days_to_expiry must be below scan.max_days_to_expiry")
    if int(sc["max_tickets"]) < 1:
        raise ConfigError("scan.max_tickets must be at least 1")
    for name, sc in cfg["simulation"]["scenarios"].items():
        unknown = set(sc or {}) - {"zero_costs", "cost_multiplier", "hedge_every_n"}
        if unknown:
            raise ConfigError(f"scenario {name!r} has unknown keys {sorted(unknown)}")
    if "official" not in cfg["simulation"]["scenarios"]:
        raise ConfigError("simulation.scenarios must include 'official'")
