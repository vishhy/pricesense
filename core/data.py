"""
PriceSense - live data acquisition and preprocessing.

Data flow
---------
1. Yahoo Finance via the `yfinance` library (primary, live, daily close).
2. Yahoo Finance chart API called directly over HTTPS (backup if yfinance fails).
3. Open-data mirrors on GitHub (datahub.io "core datasets", refreshed
   automatically from FRED / EIA) for USD/INR, Brent, WTI and Henry Hub gas.
4. The user's own CSV upload (Bring-Your-Own-Data tab).

Every loader returns a `LoadResult`, so the app always knows *where* the
numbers came from and *when* they were fetched - essential for a paid product.
"""
from __future__ import annotations

import datetime as dt
import io
import logging
from dataclasses import dataclass, field
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------
# Asset catalogue
# --------------------------------------------------------------------------
# scale  : multiply the raw quote by this (e.g. US cents -> US$)
# ccy    : currency of the (scaled) quote
# drivers: other tickers used as multivariate (exogenous) predictors
DXY = "DX-Y.NYB"  # US Dollar Index

ASSETS: dict[str, dict[str, dict]] = {
    "Currencies (FX)": {
        "USD / INR": dict(qty=100000, ticker="INR=X", unit="per US$", ccy="INR", fallback="usdinr",
                          drivers=["BZ=F", DXY], who="Importers, exporters, treasury teams"),
        "EUR / INR": dict(qty=100000, ticker="EURINR=X", unit="per EUR", ccy="INR",
                          drivers=["INR=X", DXY], who="EU-facing importers/exporters"),
        "GBP / INR": dict(qty=100000, ticker="GBPINR=X", unit="per GBP", ccy="INR",
                          drivers=["INR=X", DXY], who="UK-facing importers/exporters"),
    },
    "Energy": {
        "Brent Crude Oil": dict(qty=1000, ticker="BZ=F", unit="per barrel", ccy="USD", fallback="brent",
                                drivers=[DXY, "NG=F"], who="Logistics, airlines, chemicals, fleet owners"),
        "WTI Crude Oil": dict(qty=1000, ticker="CL=F", unit="per barrel", ccy="USD", fallback="wti",
                              drivers=[DXY, "BZ=F"], who="Refiners, petrochemicals"),
        "Natural Gas (Henry Hub)": dict(qty=10000, ticker="NG=F", unit="per MMBtu", ccy="USD", fallback="natgas",
                                        drivers=[DXY, "BZ=F"], who="Fertiliser, ceramics, city-gas users"),
    },
    "Metals": {
        "Gold": dict(qty=100, ticker="GC=F", unit="per troy oz", ccy="USD",
                     drivers=[DXY, "INR=X"], who="Jewellers, bullion traders"),
        "Silver": dict(qty=1000, ticker="SI=F", unit="per troy oz", ccy="USD",
                       drivers=[DXY, "GC=F"], who="Jewellers, solar-panel & electronics makers"),
        "Copper": dict(qty=20000, ticker="HG=F", unit="per lb", ccy="USD",
                       drivers=[DXY, "BZ=F"], who="Cable, motor, EV & electrical manufacturers"),
        "Aluminium": dict(qty=50, ticker="ALI=F", unit="per tonne", ccy="USD",
                          drivers=[DXY, "HG=F"], who="Auto-component, packaging, construction"),
    },
    "Agri commodities": {
        "Cotton": dict(qty=50000, ticker="CT=F", unit="per lb", ccy="USD", scale=0.01,
                       drivers=[DXY, "BZ=F"], who="Textile & apparel MSMEs (Tiruppur, Surat)"),
        "Sugar #11": dict(qty=100000, ticker="SB=F", unit="per lb", ccy="USD", scale=0.01,
                          drivers=[DXY, "BZ=F"], who="Food processors, confectioners, beverage makers"),
        "Soybean Oil": dict(qty=50000, ticker="ZL=F", unit="per lb", ccy="USD", scale=0.01,
                            drivers=[DXY, "BZ=F"], who="Edible-oil importers, FMCG, restaurants"),
        "Wheat": dict(qty=10000, ticker="ZW=F", unit="per bushel", ccy="USD", scale=0.01,
                      drivers=[DXY, "ZC=F"], who="Flour mills, bakeries"),
    },
    "Sustainability & markets": {
        "Global Carbon Allowances (KRBN)": dict(qty=1000, ticker="KRBN", unit="per unit", ccy="USD",
                                                drivers=["BZ=F", "NG=F"],
                                                who="Exporters facing EU CBAM, ESG teams"),
        "Nifty 50 Index": dict(qty=1, ticker="^NSEI", unit="index points", ccy="INR",
                               drivers=["INR=X", "BZ=F"], who="Treasury teams investing surplus cash"),
    },
}

# Open-data mirrors (used only if Yahoo Finance is unreachable)
_GH = "https://raw.githubusercontent.com/datasets"
FALLBACKS = {
    "usdinr": (f"{_GH}/exchange-rates/main/data/daily.csv", "India"),
    "brent": (f"{_GH}/oil-prices/main/data/brent-daily.csv", None),
    "wti": (f"{_GH}/oil-prices/main/data/wti-daily.csv", None),
    "natgas": (f"{_GH}/natural-gas/main/data/daily.csv", None),
}
TICKER_TO_FALLBACK = {"INR=X": "usdinr", "BZ=F": "brent", "CL=F": "wti", "NG=F": "natgas"}

logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # failures are reported via LoadResult.notes

_HEADERS = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")}

FREQ_RULES = {"Daily (business days)": "B", "Weekly": "W-FRI", "Monthly": "ME"}
SEASON_LENGTH = {"B": 5, "D": 7, "W-FRI": 52, "ME": 12}
FREQ_LABEL = {"B": "business day", "D": "day", "W-FRI": "week", "ME": "month"}


def find_asset(name: str) -> dict | None:
    for group in ASSETS.values():
        if name in group:
            return group[name]
    return None


@dataclass
class LoadResult:
    series: pd.Series | None
    source: str = ""
    fetched_at: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.series is not None and len(self.series) > 30


def _now_ist() -> str:
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    return dt.datetime.now(ist).strftime("%d %b %Y, %H:%M IST")


def _clean_index(s: pd.Series) -> pd.Series:
    idx = pd.to_datetime(s.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s = pd.Series(np.asarray(s, dtype=float), index=idx.normalize())
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.dropna()


def _from_yfinance(ticker: str, years: int) -> pd.Series:
    import yfinance as yf  # imported lazily: optional in the test environment

    hist = yf.Ticker(ticker).history(period=f"{years}y", interval="1d", auto_adjust=True)
    if hist is None or hist.empty:
        raise ValueError("yfinance returned no rows")
    return _clean_index(hist["Close"])


def _from_yahoo_http(ticker: str, years: int) -> pd.Series:
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{quote(ticker)}"
    params = {"range": f"{years}y", "interval": "1d", "includeAdjustedClose": "true"}
    r = requests.get(url, params=params, headers=_HEADERS, timeout=15)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s")
    ind = res["indicators"]
    close = (ind.get("adjclose") or [{}])[0].get("adjclose") or ind["quote"][0]["close"]
    return _clean_index(pd.Series(close, index=ts))


def _from_mirror(key: str, years: int) -> pd.Series:
    url, country = FALLBACKS[key]
    r = requests.get(url, headers=_HEADERS, timeout=20)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    if country:
        df = df[df["Country"] == country]
    val_col = df.columns[-1]
    s = pd.Series(pd.to_numeric(df[val_col], errors="coerce").values,
                  index=pd.to_datetime(df["Date"]))
    s = _clean_index(s)
    start = s.index.max() - pd.DateOffset(years=years)
    return s[s.index >= start]


def load_ticker(ticker: str, years: int = 5) -> LoadResult:
    """Fetch daily closes for a Yahoo ticker, falling back gracefully."""
    notes: list[str] = []
    for label, fn in (("Yahoo Finance (live, via yfinance)", _from_yfinance),
                      ("Yahoo Finance (live, direct API)", _from_yahoo_http)):
        try:
            s = fn(ticker, years)
            if len(s) > 30:
                return LoadResult(s, label, _now_ist(), notes)
            notes.append(f"{label}: too few rows")
        except Exception as e:  # network errors, rate limits, schema changes
            notes.append(f"{label}: {type(e).__name__}")
    key = TICKER_TO_FALLBACK.get(ticker)
    if key:
        try:
            s = _from_mirror(key, years)
            return LoadResult(s, "Open-data mirror (FRED/EIA via datahub.io, GitHub)", _now_ist(), notes)
        except Exception as e:
            notes.append(f"Mirror: {type(e).__name__}")
    return LoadResult(None, "unavailable", _now_ist(), notes)


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def fix_bad_ticks(s: pd.Series, z: float = 8.0) -> tuple[pd.Series, int]:
    """Replace isolated spikes (a jump that reverses next day) by interpolation.

    A robust z-score on log-returns (median / MAD) flags candidate spikes;
    only spikes that immediately revert are treated as bad ticks, so genuine
    regime shifts (e.g. a devaluation) are left untouched.
    """
    s = s.copy()
    if (s <= 0).any() or len(s) < 20:
        return s, 0
    r = np.log(s).diff()
    med = r.median()
    mad = (r - med).abs().median() * 1.4826 or r.std()
    zs = (r - med) / (mad if mad else 1.0)
    bad = (zs.abs() > z) & (zs.shift(-1).abs() > z) & (np.sign(zs) != np.sign(zs.shift(-1)))
    n = int(bad.sum())
    if n:
        s[bad] = np.nan
        s = s.interpolate(method="time")
    return s, n


def preprocess(raw: pd.Series, rule: str, how: str = "last") -> tuple[pd.Series, dict]:
    """Clean and regularise a raw series to the requested frequency.

    how="last" suits prices (stock variables); how="sum" suits flows such as
    sales, where a week's value is the total of its days.
    """
    s = raw.dropna()
    n_raw = len(s)
    s = s[s > 0] if (s > 0).mean() > 0.99 else s  # drop rare non-positive ticks
    s, n_spikes = fix_bad_ticks(s)
    if rule in ("B", "D") and how == "last":
        full = s.asfreq(rule)
        n_missing = int(full.isna().sum())
        out = full.ffill()
    elif how == "sum":
        out = s.resample(rule).sum(min_count=1)
        n_missing = int(out.isna().sum())
        out = out.fillna(0.0)
    else:
        out = s.resample(rule).last()
        n_missing = int(out.isna().sum())
        out = out.ffill()
    out = out.dropna()
    report = {
        "Raw observations": n_raw,
        "After resampling": len(out),
        "Gaps forward-filled (holidays/no trade)": n_missing,
        "Bad ticks repaired": n_spikes,
        "First date": out.index.min().date().isoformat(),
        "Last date": out.index.max().date().isoformat(),
    }
    return out, report


def to_inr(series: pd.Series, usdinr: pd.Series) -> pd.Series:
    """Convert a US$ price series into rupees using the same-day USD/INR rate."""
    fx = usdinr.reindex(series.index.union(usdinr.index)).sort_index().ffill()
    fx = fx.reindex(series.index).bfill()
    return series * fx


def parse_uploaded_csv(file) -> tuple[pd.Series | None, str]:
    """Read a user CSV with a date column and a numeric column."""
    try:
        df = pd.read_csv(file)
    except Exception as e:
        return None, f"Could not read the file ({type(e).__name__})."
    if df.shape[1] < 2:
        return None, "The file needs at least two columns: a date and a value."
    date_col = None
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue  # numbers would parse as epoch timestamps
        parsed = max((pd.to_datetime(df[c], errors="coerce", dayfirst=dfirst) for dfirst in (False, True)),
                     key=lambda p: p.notna().mean())
        if parsed.notna().mean() > 0.9:
            date_col = c
            df[c] = parsed
            break
    if date_col is None:
        return None, "No date column found (expected something like 2024-01-31)."
    num_cols = [c for c in df.columns if c != date_col and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.9]
    if not num_cols:
        return None, "No numeric value column found."
    val = pd.to_numeric(df[num_cols[0]], errors="coerce")
    s = pd.Series(val.values, index=df[date_col]).dropna().sort_index()
    s = s.groupby(level=0).sum()
    return s, f"Using '{date_col}' as date and '{num_cols[0]}' as the value to forecast."


def infer_rule(s: pd.Series) -> str:
    """Guess the natural frequency of an uploaded series."""
    d = pd.Series(s.index).diff().dt.days.median()
    if d is None or np.isnan(d) or d <= 1.5:
        return "D"
    if d <= 8:
        return "W-FRI"
    return "ME"
