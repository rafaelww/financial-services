"""Index constituents as Yahoo tickers.

The universe is TODAY's membership of the S&P 500, DAX, MDAX and TecDAX, scraped from
Wikipedia and frozen in universe/constituents.csv. Using it for the whole history is a
deliberate, labelled survivorship bias: names that left an index or went bankrupt are absent.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests

HEADERS = {"User-Agent": "momentum-lab/0.1 (index constituent refresh)"}
SOURCES = {
    "S&P 500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "DAX": "https://en.wikipedia.org/wiki/DAX",
    "MDAX": "https://en.wikipedia.org/wiki/MDAX",
    "TecDAX": "https://de.wikipedia.org/wiki/TecDAX",
}
EXPECTED = {"S&P 500": (495, 510), "DAX": (40, 40), "MDAX": (48, 52), "TecDAX": (30, 30)}
COLUMNS = ["ticker", "name", "indices", "currency"]


def yahoo_symbol(raw: str, index: str) -> str:
    """Map an exchange symbol to Yahoo's spelling."""
    sym = str(raw).strip().upper()
    if index == "S&P 500":
        return sym.replace(".", "-")  # BRK.B -> BRK-B
    return sym if "." in sym else f"{sym}.DE"  # German lines trade on XETRA


def _tables(url: str, retries: int = 4) -> list[pd.DataFrame]:
    for attempt in range(retries):
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code == 200:
            return pd.read_html(io.StringIO(resp.text))
        time.sleep(3 * (attempt + 1))  # Wikipedia answers 429 when hit in quick succession
    raise RuntimeError(f"could not fetch {url}: HTTP {resp.status_code}")


def _constituents(index: str, symbol_prefixes: tuple[str, ...], name_cols: tuple[str, ...]) -> pd.DataFrame:
    lo, hi = EXPECTED[index]
    for table in _tables(SOURCES[index]):
        cols = {str(c): c for c in table.columns}
        sym = next((cols[c] for c in cols if c.startswith(symbol_prefixes)), None)
        name = next((cols[c] for c in cols if c in name_cols), None)
        if sym is None or name is None or not lo <= len(table) <= hi + 5:
            continue
        out = pd.DataFrame(
            {
                "ticker": [yahoo_symbol(s, index) for s in table[sym]],
                "name": table[name].astype(str).str.strip().to_list(),
            }
        )
        out = out[out["ticker"].str.match(r"^[A-Z0-9][A-Z0-9.\-]*$")].drop_duplicates("ticker")
        out["index"] = index
        out["currency"] = "USD" if index == "S&P 500" else "EUR"
        if not lo <= len(out) <= hi:
            raise RuntimeError(f"{index}: scraped {len(out)} members, expected {lo}-{hi}")
        return out
    raise RuntimeError(f"{index}: no constituent table found at {SOURCES[index]}")


def scrape_universe() -> pd.DataFrame:
    parts = [
        _constituents("S&P 500", ("Symbol",), ("Security",)),
        _constituents("DAX", ("Ticker",), ("Company",)),
        _constituents("MDAX", ("Symbol",), ("Name",)),
        _constituents("TecDAX", ("Symbol",), ("Name",)),
    ]
    allrows = pd.concat(parts, ignore_index=True)
    grouped = allrows.groupby("ticker", sort=False).agg(
        name=("name", "first"), indices=("index", "|".join), currency=("currency", "first")
    )
    return grouped.reset_index()[COLUMNS]


def save_universe(universe: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    universe[COLUMNS].to_csv(path, index=False)


def load_universe(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python -m momentum_lab universe`")
    return pd.read_csv(path, dtype=str, keep_default_na=False)[COLUMNS]
