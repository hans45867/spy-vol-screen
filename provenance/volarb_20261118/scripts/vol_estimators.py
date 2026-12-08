# -*- coding: utf-8 -*-
"""Gate B vol-estimator evidence: fit on TRAIN (2020-01-01..2022-12-31),
select on VALIDATION (2023-01-01..2024-06-30), embargo (2024-07-01..2024-12-31) excluded,
NO test-window (>= 2025-01-01) reads.

Estimators: close_to_close, parkinson, garch(1,1) [arch], ewma, yang_zhang, garman_klass.
Every validation evaluation increments n_trials.log. All inputs come from cached raw
spot payloads (runs/volarb_20261118/raw/). Deterministic code; assertions enforce the split.
"""
import os as _os  # added for publication: portable project root
PROJECT_ROOT = _os.environ.get("VOLARB_PROJECT_ROOT", ".")
import hashlib
import json
import os
import datetime as dt

import numpy as np
import pandas as pd
from arch import arch_model

RUN = (PROJECT_ROOT + "/runs/volarb_20261118")
RAW = os.path.join(RUN, "raw")
ART = os.path.join(RUN, "artifacts")
N_TRIALS_LOG = os.path.join(RUN, "n_trials.log")
os.makedirs(ART, exist_ok=True)

TRAIN_START, TRAIN_END = pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2022-12-31", tz="UTC")
VAL_START, VAL_END = pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-06-30", tz="UTC")
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
ANN = np.sqrt(252)
WINDOW = 21
YZ_K = 0.34

ASSETS = ["SPY", "QQQ", "AAPL", "MSFT", "GLD", "BTC-USD"]


def load_spot(ticker):
    fname = "yf_spot_" + ticker.replace("^", "vix_").replace("-", "_") + ".csv"
    df = pd.read_csv(os.path.join(RAW, fname))
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df = df.set_index("Date").sort_index()
    return df


def realized_vol(df, window=WINDOW):
    """Rolling close-to-close realized vol (annualized), benchmark target."""
    ret = np.log(df["Close"] / df["Close"].shift(1))
    rv = ret.rolling(window).std() * ANN
    return ret, rv


def est_close_to_close(ret):
    return ret.rolling(WINDOW).std() * ANN


def est_parkinson(df):
    hl = np.log(df["High"] / df["Low"])
    v = (hl ** 2).rolling(WINDOW).mean()
    return np.sqrt(np.clip(v / (4 * np.log(2)), 1e-12, None)) * ANN


def est_garman_klass(df):
    hl = np.log(df["High"] / df["Low"])
    co = np.log(df["Close"] / df["Open"])
    v = (0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2).rolling(WINDOW).mean()
    return np.sqrt(np.clip(v, 1e-12, None)) * ANN


def est_yang_zhang(df, alpha=YZ_K):
    """Yang-Zhang (2000): sig2 = var(overnight) + k*var(open-to-close) + (1-k)*Rogers-Satchell."""
    o = np.log(df["Open"] / df["Close"].shift(1))   # overnight return
    c = np.log(df["Close"] / df["Open"])            # open-to-close return
    h = np.log(df["High"] / df["Open"])
    l = np.log(df["Low"] / df["Open"])
    rs = (h * (h - c) + l * (l - c)).rolling(WINDOW).mean()
    ov = ((o - o.rolling(WINDOW).mean()) ** 2).rolling(WINDOW).mean()
    vc = c.rolling(WINDOW).var()
    yz2 = ov + alpha * vc + (1 - alpha) * rs
    return np.sqrt(np.clip(yz2, 1e-12, None)) * ANN


def fit_ewma_lambda(ret_train, rv_train):
    """Fit EWMA lambda on TRAIN only (RMSE vs realized on train)."""
    grid = np.arange(0.85, 0.995, 0.005)
    best_l, best_rmse = 0.94, np.inf
    for lam in grid:
        est = np.sqrt(np.clip(ret_train.ewm(alpha=1 - lam).var(), 1e-12, None)) * ANN
        m = est.notna() & rv_train.notna()
        rmse = np.sqrt(np.mean((est[m] - rv_train[m]) ** 2))
        if rmse < best_rmse:
            best_rmse, best_l = rmse, lam
    return float(best_l), float(best_rmse)


def est_ewma(ret, lam):
    return np.sqrt(np.clip(ret.ewm(alpha=1 - lam).var(), 1e-12, None)) * ANN


def fit_garch_train(ret_train):
    """Fit GARCH(1,1) on TRAIN returns; return params + last conditional var (init for OOS)."""
    am = arch_model(ret_train, mean="constant", vol="GARCH", p=1, q=1, rescale=False)
    res = am.fit(disp="off", show_warning=False)
    params = {"omega": float(res.params["omega"]), "alpha": float(res.params["alpha[1]"]),
              "beta": float(res.params["beta[1]"]), "mu": float(res.params["mu"])}
    init_var = float(res.conditional_volatility[-1] ** 2)
    return params, init_var


def garch_path_var(ret, params, init_var):
    """Deterministic GARCH(1,1) conditional-variance path with fixed (train-fitted) params."""
    w, a, b, mu = params["omega"], params["alpha"], params["beta"], params["mu"]
    var = np.empty(len(ret))
    prev = init_var
    for i, r in enumerate(ret.values):
        eps = r - mu
        var[i] = w + a * eps ** 2 + b * prev
        prev = var[i]
    return pd.Series(var, index=ret.index)


def rmse(a, b):
    m = a.notna() & b.notna()
    if int(m.sum()) == 0:
        return np.nan
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def mean_vol(a):
    m = a.notna()
    return float(a[m].mean()) if int(m.sum()) else np.nan


def log_trial(asset, estimator, params, val_rmse, trial_idx):
    cfg = json.dumps({"asset": asset, "estimator": estimator, "params": params}, sort_keys=True)
    cfg_hash = hashlib.sha256(cfg.encode("utf-8")).hexdigest()[:12]
    val_rmse_str = ("nan" if val_rmse is None or (isinstance(val_rmse, float) and np.isnan(val_rmse))
                    else "{:.6f}".format(val_rmse))
    line = "{} asset={} estimator={} validation_evaluation trial_index={} config_sha256={} val_rmse={}".format(
        dt.datetime.now().isoformat(timespec="seconds"), asset, estimator, trial_idx, cfg_hash, val_rmse_str)
    with open(N_TRIALS_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return cfg_hash


def main():
    if os.path.exists(N_TRIALS_LOG):
        os.remove(N_TRIALS_LOG)

    rows = []
    trial_idx = 0
    for asset in ASSETS:
        df_full = load_spot(asset)
        # fetch integrity: cached payload must extend to at least the test start (data exists)
        assert df_full.index.max() >= TEST_START, "cached payload missing post-2024 data"
        # ---- split guards: working set NEVER touches the test window
        df = df_full[(df_full.index >= TRAIN_START) & (df_full.index < TEST_START)]
        assert (df.index < TEST_START).all(), "test-window data present in working input"
        train_mask = (df.index >= TRAIN_START) & (df.index <= TRAIN_END)
        val_mask = (df.index >= VAL_START) & (df.index <= VAL_END)
        assert df.index[train_mask].max() <= TRAIN_END, "fitting input exceeds train_end"
        assert df.index[val_mask].min() >= VAL_START and df.index[val_mask].max() <= VAL_END, \
            "validation range violation"
        assert int(val_mask.sum()) > 0, "no validation rows"
        # embargo (2024-07-01..2024-12-31) is excluded from ALL fitting and evaluation below
        # by construction (we only evaluate on train_mask / val_mask).

        ret, rv = realized_vol(df)
        ret_train = ret[train_mask]
        rv_train = rv[train_mask]
        rv_val = rv[val_mask]

        # ---- close_to_close
        est_full = est_close_to_close(ret)
        tr_rmse = rmse(est_full[train_mask], rv_train)
        va_rmse = rmse(est_full[val_mask], rv_val)
        log_trial(asset, "close_to_close", {"window": WINDOW}, va_rmse, trial_idx); trial_idx += 1
        rows.append({"asset": asset, "estimator": "close_to_close", "params": json.dumps({"window": WINDOW}),
                     "train_rmse": tr_rmse, "val_rmse": va_rmse,
                     "train_mean_vol": mean_vol(est_full[train_mask]), "val_mean_vol": mean_vol(est_full[val_mask])})

        # ---- parkinson
        est_full = est_parkinson(df)
        tr_rmse = rmse(est_full[train_mask], rv_train)
        va_rmse = rmse(est_full[val_mask], rv_val)
        log_trial(asset, "parkinson", {"window": WINDOW}, va_rmse, trial_idx); trial_idx += 1
        rows.append({"asset": asset, "estimator": "parkinson", "params": json.dumps({"window": WINDOW}),
                     "train_rmse": tr_rmse, "val_rmse": va_rmse,
                     "train_mean_vol": mean_vol(est_full[train_mask]), "val_mean_vol": mean_vol(est_full[val_mask])})

        # ---- garman_klass
        est_full = est_garman_klass(df)
        tr_rmse = rmse(est_full[train_mask], rv_train)
        va_rmse = rmse(est_full[val_mask], rv_val)
        log_trial(asset, "garman_klass", {"window": WINDOW}, va_rmse, trial_idx); trial_idx += 1
        rows.append({"asset": asset, "estimator": "garman_klass", "params": json.dumps({"window": WINDOW}),
                     "train_rmse": tr_rmse, "val_rmse": va_rmse,
                     "train_mean_vol": mean_vol(est_full[train_mask]), "val_mean_vol": mean_vol(est_full[val_mask])})

        # ---- yang_zhang
        est_full = est_yang_zhang(df)
        tr_rmse = rmse(est_full[train_mask], rv_train)
        va_rmse = rmse(est_full[val_mask], rv_val)
        log_trial(asset, "yang_zhang", {"window": WINDOW, "k": YZ_K}, va_rmse, trial_idx); trial_idx += 1
        rows.append({"asset": asset, "estimator": "yang_zhang", "params": json.dumps({"window": WINDOW, "k": YZ_K}),
                     "train_rmse": tr_rmse, "val_rmse": va_rmse,
                     "train_mean_vol": mean_vol(est_full[train_mask]), "val_mean_vol": mean_vol(est_full[val_mask])})

        # ---- ewma (lambda FIT on train only)
        best_l, _fit_rmse = fit_ewma_lambda(ret_train.dropna(), rv_train)
        est_full = est_ewma(ret, best_l)
        tr_rmse = rmse(est_full[train_mask], rv_train)
        va_rmse = rmse(est_full[val_mask], rv_val)
        log_trial(asset, "ewma", {"lambda": best_l}, va_rmse, trial_idx); trial_idx += 1
        rows.append({"asset": asset, "estimator": "ewma", "params": json.dumps({"lambda": best_l}),
                     "train_rmse": tr_rmse, "val_rmse": va_rmse,
                     "train_mean_vol": mean_vol(est_full[train_mask]), "val_mean_vol": mean_vol(est_full[val_mask])})

        # ---- garch(1,1) (params FIT on train only; OOS = deterministic recursion on validation)
        ret_train_d = ret_train.dropna()
        params, init_var = fit_garch_train(ret_train_d)
        var_train = garch_path_var(ret_train_d, params, init_var)
        est_train = np.sqrt(np.clip(var_train, 1e-12, None)) * ANN
        tr_rmse = rmse(est_train, rv_train)
        ret_val_d = ret[val_mask].dropna()
        var_val = garch_path_var(ret_val_d, params, init_var)
        est_val = np.sqrt(np.clip(var_val, 1e-12, None)) * ANN
        va_rmse = rmse(est_val, rv_val)
        log_trial(asset, "garch", params, va_rmse, trial_idx); trial_idx += 1
        rows.append({"asset": asset, "estimator": "garch", "params": json.dumps(params),
                     "train_rmse": tr_rmse, "val_rmse": va_rmse,
                     "train_mean_vol": mean_vol(est_train), "val_mean_vol": mean_vol(est_val)})

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ART, "vol_estimates.csv"), index=False)
    with open(N_TRIALS_LOG, "a", encoding="utf-8") as f:
        f.write("n_trials_total={}\n".format(trial_idx))
    print("n_trials evaluations:", trial_idx)
    print("wrote:", os.path.join(ART, "vol_estimates.csv"))
    print("\nmean RMSE by estimator (annualized vol units):")
    print(out.groupby("estimator")[["train_rmse", "val_rmse"]].mean().round(6).to_string())
    print("\nper estimator per asset val_rmse:")
    print(out.pivot_table(index="estimator", columns="asset", values="val_rmse").round(6).to_string())


if __name__ == "__main__":
    main()
