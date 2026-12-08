"""Loading and validating the input dataset.

The input files keep the formats of their providers, so payloads written by
`volarb fetch` (or cached by the original run) are used without conversion:

  btc_spot      Yahoo Finance daily CSV  (Date, Open, High, Low, Close, [Adj Close], Volume)
  vix           Yahoo Finance daily CSV  (^VIX; stress-regime input)
  rate_3m/1y    FRED CSV                 (observation_date, DGS3MO | DGS1), percent
  book_summary  Deribit public/get_book_summary_by_currency?currency=BTC&kind=option
  instruments   Deribit public/get_instruments?currency=BTC&kind=option&expired=false

Every check here raises RequiredDataError. Nothing is forward-filled or substituted to
paper over missing BTC data.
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

INSTRUMENT_RE = re.compile(r"^BTC-(\d{1,2}[A-Z]{3}\d{2})-(\d+)-([CP])$")


@dataclass
class Dataset:
    spot: pd.DataFrame            # naive daily DatetimeIndex; Open, High, Low, Close, Volume
    vix: pd.Series                # ^VIX close, naive daily DatetimeIndex
    rate_3m: pd.Series            # percent, naive DatetimeIndex, missing quotes dropped
    rate_1y: pd.Series
    book: list                    # Deribit book-summary rows
    instruments: list             # Deribit instrument rows
    snapshot_time: pd.Timestamp   # tz-aware UTC
    files: dict = field(default_factory=dict)   # key -> {"file", "sha256", "bytes"}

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


def _read_daily_csv(path: Path, key: str, cols) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pandas raises several types for malformed files
        raise RequiredDataError(f"cannot read '{key}' ({path.name}): {exc}") from exc
    missing = [c for c in ["Date", *cols] if c not in df.columns]
    if missing:
        raise RequiredDataError(f"'{key}' ({path.name}) lacks columns {missing}")
    d = pd.to_datetime(df["Date"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    df = df.assign(_d=d).dropna(subset=["_d"])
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


def _read_deribit(path: Path, key: str) -> list:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RequiredDataError(f"'{key}' ({path.name}) is not valid JSON: {exc}") from exc
    rows = payload.get("result") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise RequiredDataError(f"'{key}' ({path.name}) contains no Deribit rows")
    return rows


def _snapshot_time(cfg: dict, data_dir: Path) -> pd.Timestamp:
    t = cfg["data"].get("snapshot_time_utc")
    if not t:
        meta = data_dir / "snapshot_meta.json"
        if meta.is_file():
            t = json.loads(meta.read_text(encoding="utf-8")).get("book_summary_fetched_at_utc")
    if not t:
        raise RequiredDataError("snapshot time unknown: set data.snapshot_time_utc or provide "
                                "snapshot_meta.json with book_summary_fetched_at_utc")
    ts = pd.Timestamp(str(t))
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def load_dataset(cfg: dict) -> Dataset:
    """Load every input file and check it is usable for the configured run."""
    data_dir = Path(cfg["data"]["dir"])
    if not data_dir.is_dir():
        raise RequiredDataError(f"data directory not found: {data_dir}")
    names = cfg["data"]["files"]
    paths = {k: _require_file(data_dir, names[k], k) for k in
             ("btc_spot", "vix", "rate_3m", "rate_1y", "book_summary", "instruments")}

    spot = _read_daily_csv(paths["btc_spot"], "btc_spot", ["Open", "High", "Low", "Close", "Volume"])
    vix = _read_daily_csv(paths["vix"], "vix", ["Close"])["Close"].dropna()
    r3 = _read_fred(paths["rate_3m"], "rate_3m")
    r1 = _read_fred(paths["rate_1y"], "rate_1y")
    book = _read_deribit(paths["book_summary"], "book_summary")
    instruments = _read_deribit(paths["instruments"], "instruments")
    snap = _snapshot_time(cfg, data_dir)

    _validate_spot(spot, cfg)
    _validate_book(book)
    if vix.empty:
        raise RequiredDataError("'vix' has no closing values")
    files = {k: {"file": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size}
             for k, p in paths.items()}
    ds = Dataset(spot=spot, vix=vix, rate_3m=r3, rate_1y=r1, book=book,
                 instruments=instruments, snapshot_time=snap, files=files)
    snap_day = snap.tz_localize(None).normalize()
    if r3.index.min() > snap_day or r1.index.min() > snap_day:
        raise RequiredDataError("rate series have no observation on or before the snapshot date")
    return ds


def _validate_spot(spot: pd.DataFrame, cfg: dict) -> None:
    sd = split_dates(cfg)
    first, last = spot.index.min(), spot.index.max()
    gap = int(cfg["data"]["max_start_gap_days"])
    if first > sd["train_start"] + pd.Timedelta(days=gap):
        raise RequiredDataError(
            f"BTC spot history starts {first.date()}, after train_start {sd['train_start'].date()} "
            f"(+{gap}d allowed): the estimators cannot be fitted on the declared train window")
    if last < sd["test_end"]:
        raise RequiredDataError(
            f"BTC spot history ends {last.date()}, before test_end {sd['test_end'].date()}")
    window = spot.loc[sd["train_start"]:sd["test_end"]]
    bad = window[~np.isfinite(window["Close"]) | (window["Close"] <= 0)]
    if len(bad):
        raise RequiredDataError(f"BTC spot has {len(bad)} missing or non-positive closes between "
                                f"train_start and test_end (first {bad.index[0].date()}); refusing to fill")
    ohlc = window[["Open", "High", "Low"]]
    if (~np.isfinite(ohlc)).any().any() or (ohlc <= 0).any().any():
        raise RequiredDataError("BTC spot has missing or non-positive Open/High/Low values; "
                                "the range-based estimators need them")


def _validate_book(book: list) -> None:
    usable = [r for r in book
              if isinstance(r, dict) and INSTRUMENT_RE.match(str(r.get("instrument_name", "")))
              and isinstance(r.get("mark_iv"), (int, float))]
    if not usable:
        raise RequiredDataError("Deribit book summary has no BTC option rows with mark_iv")


def parse_instrument(name: str) -> dict:
    """BTC-<DDMMMYY>-<STRIKE>-<C|P> -> strike, option type and expiry date."""
    m = INSTRUMENT_RE.match(name)
    if not m:
        raise ValueError(f"unexpected Deribit instrument name: {name}")
    expiry = pd.Timestamp(pd.to_datetime(m.group(1), format="%d%b%y")).normalize()
    return {"strike": float(m.group(2)), "option_type": "call" if m.group(3) == "C" else "put",
            "expiry": expiry}


def rate_curve(series: pd.Series) -> pd.Series:
    """Daily series linearly interpolated between quoted dates (both ends held)."""
    full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))
    return full.interpolate(method="linear", limit_direction="both").astype(float)


def last_on_or_before(series: pd.Series, when: pd.Timestamp) -> float:
    past = series[series.index <= when]
    if past.empty:
        raise RequiredDataError(f"no observation on or before {when.date()}")
    return float(past.iloc[-1])
