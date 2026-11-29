"""Daily bars from Yahoo Finance and the USD/EUR reference rate from the Bundesbank.

Each symbol is cached as one parquet file. A nightly update asks Yahoo only for the last two
weeks and appends the new sessions, but only after the overlapping rows match the cache: a
dividend or split rescales Yahoo's whole adjusted history, and then the symbol is refetched.
"""
from __future__ import annotations

import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
BUNDESBANK_USD = "https://api.statistiken.bundesbank.de/rest/data/BBEX3/D.USD.EUR.BB.AC.000"
ECB_USD = "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A"
# Yahoo answers 429 to a full browser User-Agent that arrives without cookies; the bare
# product token is served.
HEADERS = {"User-Agent": "Mozilla/5.0"}
COLUMNS = ["close", "adjclose", "volume", "dividend", "split"]
OVERLAP_DAYS = 14


class SymbolNotFound(Exception):
    pass


class DownloadError(Exception):
    pass


def _local_dates(timestamps, tz: str) -> pd.DatetimeIndex:
    stamps = pd.to_datetime(list(timestamps), unit="s", utc=True)
    return stamps.tz_convert(tz).tz_localize(None).normalize()


def _events_on_sessions(events: dict | None, tz: str, sessions: pd.DatetimeIndex) -> list[tuple]:
    """Pin each corporate-action event to the first session on or after its date."""
    out = []
    for ev in (events or {}).values():
        day = _local_dates([ev["date"]], tz)[0]
        pos = sessions.searchsorted(day)
        if pos < len(sessions):
            out.append((sessions[pos], ev))
    return out


def parse_chart(payload: dict, now: float | None = None) -> pd.DataFrame:
    """Turn a v8 chart payload into a frame indexed by exchange-local session date.

    `close` is split-adjusted, `adjclose` is split- and dividend-adjusted, `dividend` is the
    split-adjusted cash amount on its ex-date. A session that is still trading is dropped.
    """
    chart = payload.get("chart") or {}
    if chart.get("error") or not chart.get("result"):
        raise DownloadError(str(chart.get("error") or "empty result"))
    res = chart["result"][0]
    meta = res["meta"]
    tz = meta.get("exchangeTimezoneName") or "UTC"
    stamps = res.get("timestamp") or []
    if not stamps:
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"), dtype=float)

    quote = res["indicators"]["quote"][0]
    adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose") or quote["close"]
    df = pd.DataFrame(
        {"close": quote["close"], "adjclose": adj, "volume": quote.get("volume")},
        index=_local_dates(stamps, tz),
        dtype=float,
    )
    df = df[df["close"].notna() & df["adjclose"].notna() & (df["close"] > 0)]

    period = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    now = time.time() if now is None else now
    if period.get("start") and period.get("end") and period["start"] <= now < period["end"]:
        df = df[df.index != _local_dates([period["start"]], tz)[0]]

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["dividend"] = 0.0
    df["split"] = 1.0
    events = res.get("events") or {}
    for day, ev in _events_on_sessions(events.get("dividends"), tz, df.index):
        df.loc[day, "dividend"] += float(ev["amount"])
    for day, ev in _events_on_sessions(events.get("splits"), tz, df.index):
        if ev.get("denominator"):
            df.loc[day, "split"] *= float(ev["numerator"]) / float(ev["denominator"])
    df.index.name = "date"
    return df[COLUMNS]


def merge_incremental(cached: pd.DataFrame, fresh: pd.DataFrame, tol: float = 2e-5) -> pd.DataFrame | None:
    """Append new sessions when the overlap proves history is unchanged; None means refetch.

    Yahoo's adjusted closes wobble by about 1e-6 between identical requests, so the tolerance
    sits above that and far below the smallest dividend rescaling worth catching.
    """
    overlap = cached.index.intersection(fresh.index)
    if len(overlap) < 2:
        return None
    cols = ["close", "adjclose"]
    if not np.allclose(cached.loc[overlap, cols], fresh.loc[overlap, cols], rtol=tol, atol=0.0):
        return None
    new = fresh[fresh.index > cached.index[-1]]
    if (new["dividend"] != 0).any() or (new["split"] != 1).any():
        return None
    return pd.concat([cached, new]) if len(new) else cached


class PriceStore:
    def __init__(self, root: Path):
        self.dir = Path(root) / "prices"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, symbol: str) -> Path:
        return self.dir / f"{symbol.replace('^', '_idx_')}.parquet"

    def read(self, symbol: str) -> pd.DataFrame | None:
        path = self.path(symbol)
        return pd.read_parquet(path) if path.exists() else None

    def write(self, symbol: str, df: pd.DataFrame) -> None:
        tmp = self.path(symbol).with_suffix(".tmp")
        df.to_parquet(tmp)
        tmp.replace(self.path(symbol))


def _get(session: requests.Session, url: str, params: dict, retries: int = 6) -> requests.Response:
    last = "no attempt"
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, headers=HEADERS, timeout=30)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                raise SymbolNotFound(url)
            last = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            last = type(exc).__name__
        time.sleep(min(60.0, 2.0**attempt) + random.random())
    raise DownloadError(f"{url}: {last} after {retries} attempts")


def fetch_chart(symbol: str, start: pd.Timestamp, session: requests.Session) -> pd.DataFrame:
    params = {
        "period1": int(pd.Timestamp(start).timestamp()),
        "period2": int(time.time()) + 86_400,
        "interval": "1d",
        "events": "div,splits",
        "includeAdjustedClose": "true",
    }
    return parse_chart(_get(session, YAHOO_CHART.format(symbol=symbol), params).json())


def update_symbol(store: PriceStore, symbol: str, start: pd.Timestamp, session: requests.Session) -> dict:
    cached = store.read(symbol)
    status, df = "full", None
    if cached is not None and len(cached):
        fresh = fetch_chart(symbol, cached.index[-1] - pd.Timedelta(days=OVERLAP_DAYS), session)
        df = merge_incremental(cached, fresh)
        if df is not None:
            status = "appended" if len(df) > len(cached) else "unchanged"
    if df is None:
        df = fetch_chart(symbol, start, session)
        if df.empty:
            raise DownloadError(f"{symbol}: no rows")
    if status != "unchanged":
        store.write(symbol, df)
    return {
        "symbol": symbol,
        "status": status,
        "rows": len(df),
        "first": df.index[0].date().isoformat(),
        "last": df.index[-1].date().isoformat(),
    }


def update_all(
    store: PriceStore,
    symbols: list[str],
    start: str | pd.Timestamp,
    workers: int = 6,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Update every symbol; failures are recorded in the returned log, never raised."""
    start = pd.Timestamp(start)
    local = threading.local()

    def work(symbol: str) -> dict:
        if not hasattr(local, "session"):
            local.session = requests.Session()
        time.sleep(random.uniform(0.05, 0.25))  # stay well under Yahoo's rate limit
        try:
            return update_symbol(store, symbol, start, local.session)
        except SymbolNotFound:
            return {"symbol": symbol, "status": "not_found"}
        except Exception as exc:  # one bad symbol must not stop the nightly run
            return {"symbol": symbol, "status": "failed", "error": f"{type(exc).__name__}: {exc}"[:200]}

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, s) for s in symbols]
        for i, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if progress and (i % 50 == 0 or i == len(symbols)):
                progress(f"  {i}/{len(symbols)} symbols")
    return pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)


def _parse_rate_csv(text: str, date_col: int, value_col: int) -> pd.Series:
    rows = {}
    for line in text.splitlines():
        parts = line.split(",")
        if len(parts) > max(date_col, value_col) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", parts[date_col]):
            try:
                rows[pd.Timestamp(parts[date_col])] = float(parts[value_col])
            except ValueError:
                continue  # "." marks a day without a fixing
    return pd.Series(rows, name="usd_per_eur", dtype=float).sort_index()


def fetch_usd_per_eur(session: requests.Session, start: str = "1999-01-01") -> pd.Series:
    """ECB euro reference rate (EUR 1 = USD x) from the Bundesbank, falling back to the ECB."""
    try:
        resp = _get(session, BUNDESBANK_USD, {"format": "csv", "lang": "en", "startPeriod": start}, retries=3)
        rates = _parse_rate_csv(resp.text, 0, 1)
    except DownloadError:
        rates = pd.Series(dtype=float)
    if len(rates) < 100:
        resp = _get(session, ECB_USD, {"format": "csvdata", "startPeriod": start}, retries=3)
        header = resp.text.splitlines()[0].split(",")
        rates = _parse_rate_csv(resp.text, header.index("TIME_PERIOD"), header.index("OBS_VALUE"))
    if len(rates) < 100:
        raise DownloadError("USD/EUR reference rate unavailable from Bundesbank and ECB")
    rates.index.name = "date"
    return rates


def update_fx(root: Path, session: requests.Session | None = None) -> pd.Series:
    rates = fetch_usd_per_eur(session or requests.Session())
    rates.to_frame().to_parquet(Path(root) / "fx_usd_per_eur.parquet")
    return rates


def load_fx(root: Path) -> pd.Series:
    return pd.read_parquet(Path(root) / "fx_usd_per_eur.parquet")["usd_per_eur"]
