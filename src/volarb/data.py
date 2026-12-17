"""Loading and validating the input dataset.

The input files keep the formats of their providers, so files written by `volarb fetch`
are used without conversion:

  spot          Yahoo Finance daily CSV  (Date, Open, High, Low, Close, [Adj Close], Volume in shares)
  dividends     Yahoo Finance CSV        (Date = ex-dividend date, Dividends in USD per share)
  vix           Yahoo Finance daily CSV  (^VIX; stress-regime input)
  rate_3m/1y    FRED CSV                 (observation_date, DGS3MO | DGS1), percent
  option_chain  Yahoo Finance option chain, all fetched expiries in one CSV
                (contractSymbol, lastTradeDate, strike, bid, ask, volume, openInterest,
                 impliedVolatility, ...); prices in USD per share

Every check here raises RequiredDataError. Nothing is forward-filled or substituted to
paper over missing data.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import split_dates
from .errors import RequiredDataError

# OCC option symbol: ROOT + YYMMDD + C|P + strike x 1000 (8 digits), e.g. SPY250117C00600000
OCC_RE = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")
CHAIN_COLUMNS = ["contractSymbol", "lastTradeDate", "strike", "bid", "ask", "volume", "openInterest"]


@dataclass
class Dataset:
    spot: pd.DataFrame            # naive daily DatetimeIndex; Open, High, Low, Close, Volume (shares)
    dividends: pd.Series          # USD per share, indexed by naive ex-dividend date
    vix: pd.Series                # ^VIX close, naive daily DatetimeIndex
    rate_3m: pd.Series            # percent, naive DatetimeIndex, missing quotes dropped
    rate_1y: pd.Series
    chain: pd.DataFrame           # Yahoo option-chain rows for the configured symbol
    snapshot_time: pd.Timestamp   # tz-aware UTC
    symbol: str = "SPY"
    files: dict = field(default_factory=dict)   # key -> {"file", "sha256", "bytes"}
    synthetic: bool = False       # snapshot_meta.json says the data are invented (the example)
    duplicates: list = field(default_factory=list)  # identical repeated chain rows, counted once

    @property
    def valuation_date(self) -> pd.Timestamp:
        """Last spot date on or before the snapshot date."""
        snap = self.snapshot_time.tz_convert("UTC").tz_localize(None).normalize()
        return self.spot.index[self.spot.index <= snap].max()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_file(data_dir: Path, name: str, key: str) -> Path:
    p = data_dir / name
    if not p.is_file():
        raise RequiredDataError(f"required input '{key}' not found: {p}")
    if p.stat().st_size == 0:
        raise RequiredDataError(f"required input '{key}' is empty: {p}")
    return p


def _to_naive_dates(values) -> pd.Series:
    """Provider timestamps (any zone) -> naive dates in the provider's local calendar."""
    out = []
    for v in values:
        try:
            t = pd.Timestamp(v)
        except (ValueError, TypeError):
            out.append(pd.NaT)
            continue
        out.append(t.tz_localize(None).normalize() if t.tzinfo is not None else t.normalize())
    return pd.Series(pd.DatetimeIndex(out), index=getattr(values, "index", None))


def _read_daily_csv(path: Path, key: str, cols) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pandas raises several types for malformed files
        raise RequiredDataError(f"cannot read '{key}' ({path.name}): {exc}") from exc
    missing = [c for c in ["Date", *cols] if c not in df.columns]
    if missing:
        raise RequiredDataError(f"'{key}' ({path.name}) lacks columns {missing}")
    df = df.assign(_d=_to_naive_dates(df["Date"])).dropna(subset=["_d"])
    df = df.drop_duplicates(subset="_d", keep="first").set_index("_d").sort_index()
    df.index.name = "date"
    out = df[list(cols)].apply(pd.to_numeric, errors="coerce")
    if out.empty:
        raise RequiredDataError(f"'{key}' ({path.name}) has no rows")
    return out


def _read_fred(path: Path, key: str) -> pd.Series:
    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise RequiredDataError(f"'{key}' ({path.name}) is not a FRED two-column CSV")
    d = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    v = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s = pd.Series(v.values, index=pd.DatetimeIndex(d)).dropna()
    s = s[~s.index.isna()].sort_index()
    if s.empty:
        raise RequiredDataError(f"'{key}' ({path.name}) has no numeric observations")
    return s


def _read_option_chain(path: Path, key: str, symbol: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise RequiredDataError(f"'{key}' ({path.name}) contains no option rows") from exc
    except Exception as exc:
        raise RequiredDataError(f"cannot read '{key}' ({path.name}): {exc}") from exc
    missing = [c for c in CHAIN_COLUMNS if c not in df.columns]
    if missing:
        raise RequiredDataError(f"'{key}' ({path.name}) lacks columns {missing}")
    if df.empty:
        raise RequiredDataError(f"'{key}' ({path.name}) contains no option rows")
    df, dups = _dedupe_chain(df, path.name)
    roots = df["contractSymbol"].astype(str).str.extract(OCC_RE)[0]
    if not (roots == symbol).any():
        found = sorted(set(roots.dropna()))[:5]
        raise RequiredDataError(f"'{key}' ({path.name}) has no {symbol} contracts (found {found or 'none'})")
    out = df[roots == symbol].reset_index(drop=True)
    out.attrs["duplicates"] = dups
    return out


QUOTE_FIELDS = ["lastTradeDate", "strike", "bid", "ask", "volume", "openInterest"]


def _dedupe_chain(df: pd.DataFrame, fname: str):
    """A contract listed more than once: identical rows are counted once and reported;
    rows with different quotes stop the run, since either could be the real quote.

    Line numbers are those of the CSV file (line 1 is the header)."""
    sym = df["contractSymbol"].astype(str)
    dup = sym[sym.duplicated(keep=False)]
    groups = []
    for contract, idx in dup.groupby(dup).groups.items():
        lines = [int(i) + 2 for i in idx]
        quotes = df.loc[idx, QUOTE_FIELDS].astype(str)
        if len(quotes.drop_duplicates()) > 1:
            raise RequiredDataError(
                f"option chain ({fname}) lists {contract} on lines {_and(lines)} with different quotes; "
                "a chain lists each contract once. Re-fetch the chain, or delete the wrong line and run again")
        groups.append({"contract": contract, "csv_lines": lines})
    if groups:
        df = df[~sym.duplicated(keep="first")]
    return df, groups


def _and(items) -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _snapshot_meta(data_dir: Path) -> dict:
    meta = data_dir / "snapshot_meta.json"
    return json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}


def _snapshot_time(cfg: dict, data_dir: Path) -> pd.Timestamp:
    t = cfg["data"].get("snapshot_time_utc")
    if not t:
        meta = data_dir / "snapshot_meta.json"
        if meta.is_file():
            t = json.loads(meta.read_text(encoding="utf-8")).get("option_chain_fetched_at_utc")
    if not t:
        raise RequiredDataError("snapshot time unknown: set data.snapshot_time_utc or provide "
                                "snapshot_meta.json with option_chain_fetched_at_utc")
    ts = pd.Timestamp(str(t))
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def load_dataset(cfg: dict) -> Dataset:
    """Load every input file and check it is usable for the configured run."""
    data_dir = Path(cfg["data"]["dir"])
    if not data_dir.is_dir():
        raise RequiredDataError(f"data directory not found: {data_dir}")
    names = cfg["data"]["files"]
    symbol = str(cfg["underlying"]["symbol"]).upper()
    paths = {k: _require_file(data_dir, names[k], k) for k in
             ("spot", "dividends", "vix", "rate_3m", "rate_1y", "option_chain")}

    spot = _read_daily_csv(paths["spot"], "spot", ["Open", "High", "Low", "Close", "Volume"])
    dividends = _read_daily_csv(paths["dividends"], "dividends", ["Dividends"])["Dividends"].dropna()
    vix = _read_daily_csv(paths["vix"], "vix", ["Close"])["Close"].dropna()
    r3 = _read_fred(paths["rate_3m"], "rate_3m")
    r1 = _read_fred(paths["rate_1y"], "rate_1y")
    chain = _read_option_chain(paths["option_chain"], "option_chain", symbol)
    snap = _snapshot_time(cfg, data_dir)

    _validate_spot(spot, cfg, symbol)
    _validate_chain(chain, symbol)
    if vix.empty:
        raise RequiredDataError("'vix' has no closing values")
    if (dividends < 0).any():
        raise RequiredDataError("'dividends' has negative amounts")
    files = {k: {"file": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size}
             for k, p in paths.items()}
    ds = Dataset(spot=spot, dividends=dividends, vix=vix, rate_3m=r3, rate_1y=r1, chain=chain,
                 snapshot_time=snap, symbol=symbol, files=files,
                 synthetic=bool(_snapshot_meta(data_dir).get("synthetic", False)),
                 duplicates=chain.attrs.get("duplicates", []))
    snap_day = snap.tz_localize(None).normalize()
    if r3.index.min() > snap_day or r1.index.min() > snap_day:
        raise RequiredDataError("rate series have no observation on or before the snapshot date")
    return ds


def _validate_spot(spot: pd.DataFrame, cfg: dict, symbol: str) -> None:
    sd = split_dates(cfg)
    first, last = spot.index.min(), spot.index.max()
    gap = int(cfg["data"]["max_start_gap_days"])
    if first > sd["train_start"] + pd.Timedelta(days=gap):
        raise RequiredDataError(
            f"{symbol} spot history starts {first.date()}, after train_start {sd['train_start'].date()} "
            f"(+{gap}d allowed): the estimators cannot be fitted on the declared train window")
    if last < sd["test_end"]:
        raise RequiredDataError(
            f"{symbol} spot history ends {last.date()}, before test_end {sd['test_end'].date()}")
    window = spot.loc[sd["train_start"]:sd["test_end"]]
    bad = window[~np.isfinite(window["Close"]) | (window["Close"] <= 0)]
    if len(bad):
        raise RequiredDataError(f"{symbol} spot has {len(bad)} missing or non-positive closes between "
                                f"train_start and test_end (first {bad.index[0].date()}); refusing to fill")
    ohlc = window[["Open", "High", "Low"]]
    if (~np.isfinite(ohlc)).any().any() or (ohlc <= 0).any().any():
        raise RequiredDataError(f"{symbol} spot has missing or non-positive Open/High/Low values; "
                                "the range-based estimators need them")
    # Trading-day data: a gap of more than 7 calendar days means missing history.
    gaps = window.index.to_series().diff().dt.days
    if (gaps > 7).any():
        d = gaps[gaps > 7].index[0]
        raise RequiredDataError(f"{symbol} spot history has a gap of {int(gaps.max())} days "
                                f"(ending {d.date()}); refusing to fill")


def _validate_chain(chain: pd.DataFrame, symbol: str) -> None:
    bid = pd.to_numeric(chain["bid"], errors="coerce")
    ask = pd.to_numeric(chain["ask"], errors="coerce")
    if not ((bid > 0) & (ask > bid)).any():
        raise RequiredDataError(f"option chain has no {symbol} rows with a two-sided quote "
                                "(Yahoo shows zero bids outside US market hours; fetch during them)")


def parse_contract(symbol: str) -> dict:
    """OCC symbol -> root, strike, option type and expiry date."""
    m = OCC_RE.match(str(symbol))
    if not m:
        raise ValueError(f"unexpected option symbol: {symbol}")
    expiry = pd.Timestamp(pd.to_datetime(m.group(2), format="%y%m%d")).normalize()
    return {"root": m.group(1), "strike": int(m.group(4)) / 1000.0,
            "option_type": "call" if m.group(3) == "C" else "put", "expiry": expiry}


def trailing_dividend_yield(dividends: pd.Series, spot: float, valuation_date: pd.Timestamp) -> float:
    """Cash dividends with ex-date in the 365 days up to the valuation date, divided by spot."""
    lo = valuation_date - pd.Timedelta(days=365)
    paid = dividends[(dividends.index > lo) & (dividends.index <= valuation_date)]
    return float(paid.sum()) / float(spot)


def dividend_yield(ds: Dataset, cfg: dict, spot: float, valuation_date: pd.Timestamp) -> tuple[float, str]:
    """(yield, source): the configured value if set, otherwise the trailing 12-month yield."""
    q = cfg["underlying"].get("dividend_yield")
    if q is not None:
        return float(q), "config"
    return trailing_dividend_yield(ds.dividends, spot, valuation_date), "trailing_12m"


def rate_curve(series: pd.Series) -> pd.Series:
    """Daily series linearly interpolated between quoted dates (both ends held)."""
    full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))
    return full.interpolate(method="linear", limit_direction="both").astype(float)


def last_on_or_before(series: pd.Series, when: pd.Timestamp) -> float:
    past = series[series.index <= when]
    if past.empty:
        raise RequiredDataError(f"no observation on or before {when.date()}")
    return float(past.iloc[-1])
