"""Rebalance schedule, momentum selection and the fast total-return portfolio engine."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rebalance:
    signal_date: pd.Timestamp  # ranking uses prices up to this close
    exec_date: pd.Timestamp  # trades fill at this close (the next session)


@dataclass
class BacktestResult:
    nav: pd.Series  # daily, from the first execution date; a rebalance day shows the post-cost value
    initial: float
    holdings: list[list[str]]
    turnover: pd.Series  # traded value / portfolio value per rebalance (buys + sells)
    costs: pd.Series


def quarterly_schedule(calendar: pd.DatetimeIndex, start: str | pd.Timestamp) -> list[Rebalance]:
    """Signal on the last session of each quarter, execute on the next session.

    A quarter only produces a rebalance once its execution session exists in the calendar,
    so the running quarter never does.
    """
    start = pd.Timestamp(start)
    quarters = calendar.to_period("Q")
    last = np.flatnonzero(quarters[:-1] != quarters[1:])
    return [Rebalance(calendar[p], calendar[p + 1]) for p in last if calendar[p + 1] >= start]


def lookback_anchor(calendar: pd.DatetimeIndex, signal_date: pd.Timestamp, months: int) -> pd.Timestamp | None:
    """Last session on or before `months` calendar months ahead of the signal date."""
    pos = calendar.searchsorted(signal_date - pd.DateOffset(months=months), side="right") - 1
    return calendar[pos] if pos >= 0 else None


def momentum_scores(panel, signal_date: pd.Timestamp, months: int) -> pd.Series:
    """Total return over the lookback for every name eligible on the signal date."""
    anchor = lookback_anchor(panel.calendar, signal_date, months)
    if anchor is None:
        return pd.Series(dtype=float)
    score = panel.tr.loc[signal_date] / panel.tr.loc[anchor] - 1.0
    return score[panel.eligible(signal_date, months) & score.notna()]


def pick(scores: pd.Series, side: str, n: int) -> list[str]:
    """Top (winners) or bottom (losers) n by score; ties break alphabetically."""
    if side not in ("winners", "losers"):
        raise ValueError(f"side must be winners or losers, got {side!r}")
    ranked = scores.sort_index().sort_values(ascending=(side == "losers"), kind="mergesort")
    return ranked.index[:n].tolist()


def momentum_selections(panel, schedule: list[Rebalance], months: int, n: int, side: str) -> list[list[str]]:
    return [pick(momentum_scores(panel, r.signal_date, months), side, n) for r in schedule]


def universe_selections(panel, schedule: list[Rebalance], months: int) -> list[list[str]]:
    """Everything a momentum strategy with this lookback could have picked from."""
    return [momentum_scores(panel, r.signal_date, months).index.tolist() for r in schedule]


def post_cost_value(value: float, current: np.ndarray, target_w: np.ndarray, cost: float) -> float:
    """Solve v = value - cost * sum|v * w - current|: fees are paid out of the portfolio itself."""
    v = value
    for _ in range(100):
        nxt = value - cost * np.abs(v * target_w - current).sum()
        if abs(nxt - v) <= 1e-13 * value:
            return nxt
        v = nxt
    return v


def run_backtest(
    tr: pd.DataFrame,
    schedule: list[Rebalance],
    selections: list[list[str]],
    cost: float,
    initial: float = 100.0,
) -> BacktestResult:
    """Equal-weight the selection at each execution close and buy-and-hold in between."""
    cal = tr.index
    col = {t: i for i, t in enumerate(tr.columns)}
    prices = tr.to_numpy(dtype=float)
    pos = cal.get_indexer([r.exec_date for r in schedule])
    if len(selections) != len(schedule) or (pos < 0).any():
        raise ValueError("need one selection per rebalance, each on a calendar session")
    nav = np.full(len(cal), np.nan)
    held = np.array([], dtype=int)
    units = np.array([])
    value = initial
    turnover, costs = [], []
    for k, (p, names) in enumerate(zip(pos, selections)):
        if not names:
            raise ValueError(f"empty selection on {cal[p].date()}")
        idx = np.array([col[t] for t in names])
        if np.isnan(prices[p, idx]).any():
            raise ValueError(f"selected name without a price on {cal[p].date()}")
        current = np.zeros(prices.shape[1])
        if len(held):
            current[held] = units * prices[p, held]
            value = current.sum()
        weights = np.zeros(prices.shape[1])
        weights[idx] = 1.0 / len(idx)
        after = post_cost_value(value, current, weights, cost)
        turnover.append(np.abs(after * weights - current).sum() / value)
        costs.append(value - after)
        units = after * weights[idx] / prices[p, idx]
        held = idx
        nxt = pos[k + 1] if k + 1 < len(pos) else len(cal) - 1
        nav[p : nxt + 1] = prices[p : nxt + 1][:, idx] @ units
    dates = [r.exec_date for r in schedule]
    return BacktestResult(
        nav=pd.Series(nav, index=cal, name="nav").loc[cal[pos[0]] :],
        initial=initial,
        holdings=[list(s) for s in selections],
        turnover=pd.Series(turnover, index=dates),
        costs=pd.Series(costs, index=dates),
    )


def buy_and_hold(series: pd.Series, start: pd.Timestamp, initial: float = 100.0) -> pd.Series:
    """Benchmark path rebased to `initial` at the first execution date (no costs)."""
    s = series.loc[start:].dropna()
    return s / s.iloc[0] * initial
