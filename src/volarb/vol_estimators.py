"""Realized-volatility estimators and their train/validation evaluation.

Formulas follow the cited papers; see the README for references.

Two different questions are answered here, and they must not be confused:

* `val_rmse` (the selection metric) measures how closely each estimator tracks
  the trailing 21-day close-to-close volatility *on the same dates*. It is a smoothness /
  agreement measure. close_to_close scores 0 by construction because it is the benchmark.
* `forecast_rmse_val` (added diagnostic) measures how well each estimator, known at day t,
  predicts the realized volatility of the *next* `window` days. This is the only number
  in this module that speaks to predictive ability, and it is computed on the validation
  window only (the forward window never crosses validation_end).

Neither metric is evidence that the options the scan flags are mispriced.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .config import split_dates


def _ann(cfg) -> float:
    return float(np.sqrt(float(cfg["volatility"]["annualization_days"])))


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def est_close_to_close(ret, window, ann):
    return ret.rolling(window).std() * ann


def est_parkinson(df, window, ann):
    hl = np.log(df["High"] / df["Low"])
    v = (hl ** 2).rolling(window).mean()
    return np.sqrt(np.clip(v / (4 * np.log(2)), 1e-12, None)) * ann


def est_garman_klass(df, window, ann):
    hl = np.log(df["High"] / df["Low"])
    co = np.log(df["Close"] / df["Open"])
    v = (0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2).rolling(window).mean()
    return np.sqrt(np.clip(v, 1e-12, None)) * ann


def est_yang_zhang(df, window, k, ann):
    """Yang-Zhang (2000): var(overnight) + k*var(open-to-close) + (1-k)*Rogers-Satchell."""
    o = np.log(df["Open"] / df["Close"].shift(1))
    c = np.log(df["Close"] / df["Open"])
    h = np.log(df["High"] / df["Open"])
    lo = np.log(df["Low"] / df["Open"])
    rs = (h * (h - c) + lo * (lo - c)).rolling(window).mean()
    ov = ((o - o.rolling(window).mean()) ** 2).rolling(window).mean()
    vc = c.rolling(window).var()
    yz2 = ov + k * vc + (1 - k) * rs
    return np.sqrt(np.clip(yz2, 1e-12, None)) * ann


def est_ewma(ret, lam, ann):
    return np.sqrt(np.clip(ret.ewm(alpha=1 - lam).var(), 1e-12, None)) * ann


def lambda_grid(cfg):
    g = cfg["volatility"]["ewma_lambda_grid"]
    return np.arange(float(g["start"]), float(g["stop"]), float(g["step"]))


def fit_ewma_lambda(ret_train, rv_train, grid, ann):
    """EWMA decay fitted on TRAIN only (RMSE against trailing realized vol)."""
    best_l, best_rmse = 0.94, np.inf
    for lam in grid:
        est = est_ewma(ret_train, lam, ann)
        m = est.notna() & rv_train.notna()
        err = np.sqrt(np.mean((est[m] - rv_train[m]) ** 2))
        if err < best_rmse:
            best_rmse, best_l = err, lam
    return round(float(best_l), 6), float(best_rmse)


def fit_garch_train(ret_train):
    from arch import arch_model  # imported lazily: only the GARCH candidate needs it

    res = arch_model(ret_train, mean="constant", vol="GARCH", p=1, q=1, rescale=False).fit(
        disp="off", show_warning=False)
    params = {"omega": float(res.params["omega"]), "alpha": float(res.params["alpha[1]"]),
              "beta": float(res.params["beta[1]"]), "mu": float(res.params["mu"])}
    return params, float(res.conditional_volatility.iloc[-1] ** 2)


def garch_path_var(ret, params, init_var):
    w, a, b, mu = params["omega"], params["alpha"], params["beta"], params["mu"]
    var = np.empty(len(ret))
    prev = init_var
    for i, r in enumerate(ret.values):
        var[i] = w + a * (r - mu) ** 2 + b * prev
        prev = var[i]
    return pd.Series(var, index=ret.index)


def rmse(a, b):
    m = a.notna() & b.notna()
    if int(m.sum()) == 0:
        return np.nan
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def evaluate_estimators(spot: pd.DataFrame, cfg: dict):
    """Fit on train, evaluate on validation; never reads data on or after test_start.

    Returns (table rows, ewma lambda, trial log lines).
    """
    sd = split_dates(cfg)
    window = int(cfg["volatility"]["window"])
    k = float(cfg["volatility"]["yang_zhang_k"])
    ann = _ann(cfg)
    df = spot[(spot.index >= sd["train_start"]) & (spot.index < sd["test_start"])]
    assert df.index.max() < sd["test_start"], "test-window data reached the calibration input"
    train = (df.index >= sd["train_start"]) & (df.index <= sd["train_end"])
    val = (df.index >= sd["validation_start"]) & (df.index <= sd["validation_end"])
    if int(val.sum()) == 0 or int(train.sum()) <= window:
        raise ValueError("train/validation windows contain too little spot data")

    ret = log_returns(df["Close"])
    rv = ret.rolling(window).std() * ann
    # realized vol of the NEXT `window` days, aligned to day t; restricted so the forward
    # window ends on or before validation_end
    fwd_rv = rv.shift(-window)
    fwd_ok = val & (df.index <= sd["validation_end"] - pd.Timedelta(days=window))
    ret_train, rv_train, rv_val = ret[train], rv[train], rv[val]
    asset = str(cfg["underlying"]["symbol"]).upper()

    rows, trials = [], []

    fwd_target = fwd_rv[fwd_ok]

    def forecast_rmse(est_fwd):
        both = pd.concat([est_fwd.rename("est"), fwd_target.rename("fwd")], axis=1, join="inner").dropna()
        return float(np.sqrt(np.mean((both["est"] - both["fwd"]) ** 2))) if len(both) else np.nan

    def record(name, params, est_tr, est_va, est_fwd):
        tr, va = rmse(est_tr, rv_train), rmse(est_va, rv_val)
        fc = forecast_rmse(est_fwd)
        cfg_hash = hashlib.sha256(json.dumps({"asset": asset, "estimator": name, "params": params},
                                             sort_keys=True).encode()).hexdigest()[:12]
        trials.append(f"asset={asset} estimator={name} validation_evaluation trial_index={len(trials)} "
                      f"config_sha256={cfg_hash} val_rmse={'nan' if np.isnan(va) else f'{va:.6f}'}")
        rows.append({"estimator": name, "params": json.dumps(params, sort_keys=True),
                     "train_rmse": tr, "val_rmse": va, "forecast_rmse_val": fc,
                     "train_mean_vol": float(est_tr.mean()), "val_mean_vol": float(est_va.mean())})

    lam = None
    for name in cfg["volatility"]["candidates"]:
        if name == "close_to_close":
            e = est_close_to_close(ret, window, ann)
            record(name, {"window": window}, e[train], e[val], e[fwd_ok])
        elif name == "parkinson":
            e = est_parkinson(df, window, ann)
            record(name, {"window": window}, e[train], e[val], e[fwd_ok])
        elif name == "garman_klass":
            e = est_garman_klass(df, window, ann)
            record(name, {"window": window}, e[train], e[val], e[fwd_ok])
        elif name == "yang_zhang":
            e = est_yang_zhang(df, window, k, ann)
            record(name, {"window": window, "k": k}, e[train], e[val], e[fwd_ok])
        elif name == "ewma":
            lam, _ = fit_ewma_lambda(ret_train.dropna(), rv_train, lambda_grid(cfg), ann)
            e = est_ewma(ret, lam, ann)
            record(name, {"lambda": lam}, e[train], e[val], e[fwd_ok])
        elif name == "garch":
            ret_tr = ret_train.dropna()
            params, init_var = fit_garch_train(ret_tr)
            e_tr = np.sqrt(np.clip(garch_path_var(ret_tr, params, init_var), 1e-12, None)) * ann
            ret_va = ret[val].dropna()
            e_va = np.sqrt(np.clip(garch_path_var(ret_va, params, init_var), 1e-12, None)) * ann
            record(name, params, e_tr, e_va, e_va)
        else:
            raise ValueError(f"unknown estimator {name!r}")
    if lam is None:
        raise ValueError("the 'ewma' estimator must be among volatility.candidates (it feeds fair vol)")
    return rows, lam, trials


def fair_vol_at(spot: pd.DataFrame, valuation_date: pd.Timestamp, lam: float, cfg: dict) -> dict:
    """Blended fair vol at the valuation date: w_ewma*sigma_ewma + w_yz*sigma_yz."""
    df = spot[spot.index <= valuation_date]
    window = int(cfg["volatility"]["window"])
    ann = _ann(cfg)
    ret = log_returns(df["Close"].astype(float)).dropna()
    s_ew = float(est_ewma(ret, lam, ann).iloc[-1])
    s_yz = float(est_yang_zhang(df, window, float(cfg["volatility"]["yang_zhang_k"]), ann).iloc[-1])
    w = cfg["volatility"]["blend_weights"]
    return {"valuation_date": valuation_date.date().isoformat(), "spot": float(df["Close"].iloc[-1]),
            "sigma_ewma": s_ew, "sigma_yz": s_yz, "w_ewma": float(w["ewma"]),
            "w_yz": float(w["yang_zhang"]),
            "fair_vol": float(w["ewma"]) * s_ew + float(w["yang_zhang"]) * s_yz}
