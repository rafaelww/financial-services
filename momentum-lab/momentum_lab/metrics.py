"""Performance statistics. The risk-free rate is taken as zero throughout."""
from __future__ import annotations

import numpy as np
import pandas as pd


def years_between(index: pd.DatetimeIndex) -> float:
    return (index[-1] - index[0]).days / 365.25


def drawdown(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1.0


def perf_stats(nav: pd.Series, initial: float | None = None) -> dict[str, float]:
    """Summary of a daily value path. `initial` is the capital put in before entry costs."""
    nav = nav.dropna()
    start = nav.iloc[0] if initial is None else initial
    years = years_between(nav.index)
    rets = nav.pct_change().dropna()
    ppy = len(rets) / years
    vol = rets.std(ddof=1) * np.sqrt(ppy)
    downside = np.sqrt((np.minimum(rets, 0.0) ** 2).mean()) * np.sqrt(ppy)
    cagr = (nav.iloc[-1] / start) ** (1.0 / years) - 1.0
    max_dd = drawdown(nav).min()
    yearly = nav.groupby(nav.index.year).last().pct_change().dropna()
    return {
        "final": nav.iloc[-1] / start * 100.0,
        "cagr": cagr,
        "vol": vol,
        "sharpe": rets.mean() * ppy / vol if vol > 0 else np.nan,
        "sortino": rets.mean() * ppy / downside if downside > 0 else np.nan,
        "max_dd": max_dd,
        "calmar": cagr / abs(max_dd) if max_dd < 0 else np.nan,
        "best_year": yearly.max() if len(yearly) else np.nan,
        "worst_year": yearly.min() if len(yearly) else np.nan,
    }


def monthly_returns(nav: pd.Series) -> pd.Series:
    return nav.dropna().resample("ME").last().pct_change().dropna()


def stats_table(navs: dict[str, pd.Series], initial: float | None = None) -> pd.DataFrame:
    return pd.DataFrame({name: perf_stats(nav, initial) for name, nav in navs.items()}).T
