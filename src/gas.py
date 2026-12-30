"""Henry Hub natural gas spot price (EIA), using only what had been published at the forecast origin.

EIA releases the daily prices weekly, on Wednesdays. A price for trade date d is treated as public from
the first Wednesday after d, and a forecast made on the morning of day D may use it only if that
Wednesday is before D. Assumptions: the weekly schedule held over the whole history, holiday delays are
ignored, and later revisions are not tracked. Source: U.S. Energy Information Administration.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.eia.gov/v2/natural-gas/pri/fut/data/"
SERIES = "RNGWHHD"
KEY_FILE = Path.home() / ".eia_api_key"


def fetch_henry_hub(start: date, end: date, key: str, get=requests.get) -> pd.Series:
    """Daily prices in $/MMBtu indexed by trade date. Errors never include the URL, which holds the key."""
    params = {"api_key": key, "frequency": "daily", "data[0]": "value", "facets[series][]": SERIES,
              "start": str(start), "end": str(end), "sort[0][column]": "period", "sort[0][direction]": "asc",
              "length": 5000}
    try:
        reply = get(URL, params=params, timeout=120)
        status, body = reply.status_code, reply.json() if reply.status_code == 200 else None
    except (requests.RequestException, ValueError) as e:
        raise RuntimeError(f"EIA request failed: {type(e).__name__}") from None
    if body is None:
        raise RuntimeError(f"EIA request failed: HTTP {status}")
    rows = body["response"]["data"]
    if not rows or len(rows) >= 5000:
        raise RuntimeError(f"EIA returned {len(rows)} rows: nothing to use, or the result was cut off")
    s = pd.Series({pd.Timestamp(r["period"]): float(r["value"]) for r in rows if r["value"] is not None})
    return s.sort_index().rename("henry_hub")


def release_date(trade_date: pd.Timestamp) -> pd.Timestamp:
    """The first Wednesday strictly after the trade date."""
    days = (2 - trade_date.dayofweek) % 7 or 7
    return trade_date + pd.Timedelta(days=days)


def gas_features(prices: pd.Series, target_days: pd.DatetimeIndex) -> pd.DataFrame:
    """For each target day T (origin D = T - 1): the latest published price and the mean of the last five."""
    released = pd.DatetimeIndex([release_date(d) for d in prices.index])
    rows = []
    for target in target_days:
        known = prices[released < target - pd.Timedelta(days=1)]
        rows.append((known.iloc[-1], known.iloc[-5:].mean()) if len(known) >= 5 else (float("nan"), float("nan")))
    return pd.DataFrame(rows, index=target_days, columns=["gas_last", "gas_mean5"])
