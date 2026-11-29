"""The live side: what each strategy holds now, what it would trade next, and a ledger that
freezes every rebalance decision the first time it is seen.

Backtests are recomputed from scratch each night, so a later data revision can silently
change which names a past rebalance "would have" picked. The ledger keeps what was actually
decided; `sync_ledger` reports every case where a recomputation no longer agrees with it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .backtest import Rebalance, momentum_scores, pick
from .config import Strategy


def next_signal_date(asof: pd.Timestamp) -> pd.Timestamp:
    """Last weekday of the quarter `asof` falls in."""
    return (asof + pd.offsets.BQuarterEnd(0)).normalize()


def signal_status(asof: pd.Timestamp, today: pd.Timestamp) -> dict:
    """Where we are in the cycle. The ranking is final once the quarter's last weekday has
    passed; the trades then fill at the next session's close."""
    signal = next_signal_date(asof)
    final = asof >= signal or today.normalize() > signal
    return {
        "data_as_of": asof.date().isoformat(),
        "next_signal_date": signal.date().isoformat(),
        "weekdays_to_signal": max(len(pd.bdate_range(asof, signal)) - 1, 0),
        "signal_is_final": bool(final),
    }


def current_holdings(panel, name: str, schedule: list[Rebalance], selections: list[list[str]], labels: dict) -> pd.DataFrame:
    """Positions since the latest rebalance, with drifted weights and return since entry."""
    last, held = schedule[-1], selections[-1]
    asof = panel.calendar[-1]
    growth = panel.tr.loc[asof, held] / panel.tr.loc[last.exec_date, held]
    rows = []
    for ticker in held:
        since = last.exec_date
        for reb, sel in zip(reversed(schedule[:-1]), reversed(selections[:-1])):
            if ticker not in sel:
                break
            since = reb.exec_date
        rows.append(
            {
                "strategy": name,
                "ticker": ticker,
                "name": labels.get(ticker, ""),
                "held_since": since.date().isoformat(),
                "last_rebalance": last.exec_date.date().isoformat(),
                "return_since_rebalance": growth[ticker] - 1.0,
                "weight": growth[ticker] / growth.sum(),
            }
        )
    return pd.DataFrame(rows).sort_values("weight", ascending=False).reset_index(drop=True)


def rebalance_preview(panel, strategy: Strategy, held: list[str], labels: dict) -> pd.DataFrame:
    """The trade list if the signal were taken at the latest close."""
    asof = panel.calendar[-1]
    scores = momentum_scores(panel, asof, strategy.lookback_months)
    target = pick(scores, strategy.side, strategy.n)
    rank = {t: i + 1 for i, t in enumerate(pick(scores, strategy.side, len(scores)))}
    rows = []
    for ticker in dict.fromkeys(target + held):
        action = "HOLD" if ticker in target and ticker in held else ("BUY" if ticker in target else "SELL")
        rows.append(
            {
                "strategy": strategy.name,
                "action": action,
                "ticker": ticker,
                "name": labels.get(ticker, ""),
                "lookback_return": scores.get(ticker, float("nan")),
                "rank": rank.get(ticker),
            }
        )
    order = {"BUY": 0, "SELL": 1, "HOLD": 2}
    out = pd.DataFrame(rows)
    return out.sort_values("action", key=lambda s: s.map(order), kind="mergesort").reset_index(drop=True)


def sync_ledger(
    path: Path,
    decisions: dict[str, tuple[list[Rebalance], list[list[str]]]],
    today: pd.Timestamp,
) -> tuple[dict, pd.DataFrame]:
    """Record rebalances not yet in the ledger; report recomputed ones that differ from it.

    Entries present when the ledger is created are marked `backfill`; later ones `live`.
    Frozen entries are never rewritten.
    """
    fresh = not path.exists()
    ledger = {"created": today.date().isoformat(), "strategies": {}} if fresh else json.loads(path.read_text())
    restated = []
    for name, (schedule, selections) in decisions.items():
        entries = ledger["strategies"].setdefault(name, [])
        known = {e["exec_date"]: e for e in entries}
        for reb, sel in zip(schedule, selections):
            key = reb.exec_date.date().isoformat()
            if key not in known:
                entries.append(
                    {
                        "signal_date": reb.signal_date.date().isoformat(),
                        "exec_date": key,
                        "holdings": sorted(sel),
                        "recorded": today.date().isoformat(),
                        "source": "backfill" if fresh else "live",
                    }
                )
            elif set(known[key]["holdings"]) != set(sel):
                restated.append(
                    {
                        "strategy": name,
                        "exec_date": key,
                        "frozen_only": " ".join(sorted(set(known[key]["holdings"]) - set(sel))),
                        "recomputed_only": " ".join(sorted(set(sel) - set(known[key]["holdings"]))),
                    }
                )
        entries.sort(key=lambda e: e["exec_date"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=1))
    return ledger, pd.DataFrame(restated, columns=["strategy", "exec_date", "frozen_only", "recomputed_only"])
