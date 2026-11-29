"""Lot-level account simulation with after-tax accounting.

This is a second, independent implementation of the portfolio arithmetic: it holds shares,
receives cash dividends and sells FIFO tax lots, where the fast engine multiplies total-return
indices. With the tax rate at zero the two must agree, which is the reconciliation the
pipeline reports.

Tax model (German private investor, today's rules applied to the whole history):
  * flat rate on realised share gains and on dividends, after a yearly allowance;
  * share losses offset share gains only; unused losses carry forward indefinitely and are
    used before the allowance; they never offset dividends;
  * tax is settled at each event against the year-to-date position, so a loss later in the
    year refunds tax withheld earlier that year (as a German custodian does);
  * fees are part of the cost basis (buys) and reduce proceeds (sells).
Not modelled: foreign withholding tax and its credit, church tax, pre-2009 rules.
Dividends are reinvested, net of tax, in the paying stock at the ex-date close, free of fees.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtest import Rebalance
from .config import TaxConfig

Lot = tuple[float, float]  # (shares, cost basis per share)


@dataclass
class TaxLedger:
    cfg: TaxConfig
    year: int | None = None
    loss_pot: float = 0.0  # share losses carried in from earlier years
    stock_ytd: float = 0.0  # realised share gains minus losses this year
    income_ytd: float = 0.0  # dividends this year
    paid_ytd: float = 0.0
    paid_by_year: dict[int, float] = field(default_factory=dict)

    def _due(self, stock_ytd: float, income_ytd: float) -> float:
        taxable = max(stock_ytd - self.loss_pot, 0.0) + income_ytd
        return self.cfg.rate * max(taxable - self.cfg.allowance, 0.0)

    def roll(self, year: int) -> None:
        """Close out calendar years up to `year`: carry net share losses, reset the rest."""
        if self.year is None:
            self.year = year
        while self.year < year:
            self.loss_pot = max(self.loss_pot - self.stock_ytd, 0.0)
            self.stock_ytd = self.income_ytd = self.paid_ytd = 0.0
            self.year += 1

    def quote(self, stock_gain: float = 0.0, income: float = 0.0) -> float:
        """Tax that booking these amounts now would trigger; negative is a refund."""
        return self._due(self.stock_ytd + stock_gain, self.income_ytd + income) - self.paid_ytd

    def book(self, stock_gain: float = 0.0, income: float = 0.0) -> float:
        tax = self.quote(stock_gain, income)
        self.stock_ytd += stock_gain
        self.income_ytd += income
        self.paid_ytd += tax
        self.paid_by_year[self.year] = self.paid_by_year.get(self.year, 0.0) + tax
        return tax

    @property
    def open_loss_pot(self) -> float:
        """Loss carry-forward if the year closed now."""
        return max(self.loss_pot - self.stock_ytd, 0.0)


def fifo_sell(lots: list[Lot], shares: float) -> tuple[float, list[Lot]]:
    """Cost basis of `shares` sold first-in-first-out, and the lots left behind."""
    held = sum(q for q, _ in lots)
    if shares > held * (1.0 + 1e-9):
        raise ValueError(f"selling {shares} shares but only {held} held")
    need = min(shares, held)
    basis, rest = 0.0, []
    for qty, cost in lots:
        take = min(qty, need)
        basis += take * cost
        need -= take
        if qty - take > 1e-12 * held:
            rest.append((qty - take, cost))
    return basis, rest


def _plan_trades(
    invest: float,
    weights: np.ndarray,
    current: np.ndarray,
    held: np.ndarray,
    names: list[int],
    lots: dict[int, list[Lot]],
    price_row: np.ndarray,
    cost: float,
) -> tuple[np.ndarray, float, float]:
    """Trades that move the account to `invest * weights`: (value change per name, fees,
    realised gain). Reads the lots without changing them."""
    delta = invest * weights - current
    fees = cost * np.abs(delta).sum()
    gain = 0.0
    for i, d, h in zip(names, delta, held):
        if d < 0:
            basis, _ = fifo_sell(lots[i], min(-d / price_row[i], h))
            gain += -d * (1.0 - cost) - basis
    return delta, fees, gain


@dataclass
class AccountResult:
    nav: pd.Series  # market value of the account, after all tax paid so far
    initial: float
    liquidation_value: float  # after selling everything on the last day and settling tax
    unrealised_gain: float
    tax_paid: pd.Series  # by calendar year
    loss_pot: float
    fees: float
    dividends: float  # gross cash dividends received
    realised_gain: float


def run_account(
    px: pd.DataFrame,
    div: pd.DataFrame,
    schedule: list[Rebalance],
    selections: list[list[str]],
    cost: float,
    tax: TaxConfig,
    initial: float,
) -> AccountResult:
    """Simulate the account share by share. `px` is the split-adjusted close, `div` the cash
    dividend per share on its ex-date, both in the account currency."""
    cal = px.index
    col = {t: i for i, t in enumerate(px.columns)}
    price = px.to_numpy(dtype=float)
    dividend = div.reindex(index=cal, columns=px.columns).fillna(0.0).to_numpy(dtype=float)
    pos = cal.get_indexer([r.exec_date for r in schedule])
    if len(selections) != len(schedule) or (pos < 0).any():
        raise ValueError("need one selection per rebalance, each on a calendar session")
    end = len(cal) - 1
    ledger = TaxLedger(tax)
    lots: dict[int, list[Lot]] = {}
    nav = np.full(len(cal), np.nan)
    cash = initial
    fees_total = div_total = realised_total = 0.0

    def shares_of(i: int) -> float:
        return sum(q for q, _ in lots[i])

    for k, p in enumerate(pos):
        ledger.roll(cal[p].year)
        target = [col[t] for t in selections[k]]
        names = sorted(set(lots) | set(target))
        held = np.array([shares_of(i) if i in lots else 0.0 for i in names])
        current = held * np.array([price[p, i] if h else 0.0 for i, h in zip(names, held)])
        if np.isnan(price[p, target]).any():
            raise ValueError(f"selected name without a price on {cal[p].date()}")
        weights = np.array([1.0 / len(target) if i in set(target) else 0.0 for i in names])
        gross = cash + current.sum()

        # What is left to invest depends on fees and tax, which depend on the trades.
        invest = gross
        for _ in range(200):
            _, fees, gain = _plan_trades(invest, weights, current, held, names, lots, price[p], cost)
            nxt = gross - fees - ledger.quote(stock_gain=gain)
            done = abs(nxt - invest) <= 1e-12 * gross
            invest = nxt
            if done:
                break
        delta, fees, gain = _plan_trades(invest, weights, current, held, names, lots, price[p], cost)
        for i, d, h in zip(names, delta, held):
            if d < 0:
                _, rest = fifo_sell(lots[i], min(-d / price[p, i], h))
                if rest:
                    lots[i] = rest
                else:
                    del lots[i]
            elif d > 0:
                lots.setdefault(i, []).append((d / price[p, i], price[p, i] * (1.0 + cost)))
        tax_now = ledger.book(stock_gain=gain)
        cash = gross - fees - tax_now - invest  # zero up to rounding: everything is invested
        fees_total += fees
        realised_total += gain

        names = sorted(lots)
        shares = np.array([shares_of(i) for i in names])
        nxt = pos[k + 1] if k + 1 < len(pos) else end
        nav[p] = price[p, names] @ shares + cash
        cursor = p
        window = dividend[p + 1 : nxt + 1][:, names]
        for r in np.flatnonzero(window.any(axis=1)):
            t = p + 1 + r
            nav[cursor + 1 : t] = price[cursor + 1 : t][:, names] @ shares + cash
            ledger.roll(cal[t].year)
            for c in np.flatnonzero(window[r]):
                i = names[c]
                gross_div = shares[c] * window[r, c]
                net = gross_div - ledger.book(income=gross_div)
                lots[i].append((net / price[t, i], price[t, i]))
                shares[c] += net / price[t, i]
                div_total += gross_div
            nav[t] = price[t, names] @ shares + cash
            cursor = t
        nav[cursor + 1 : nxt + 1] = price[cursor + 1 : nxt + 1][:, names] @ shares + cash

    names = sorted(lots)
    ledger.roll(cal[end].year)
    market = sum(shares_of(i) * price[end, i] for i in names)
    basis = sum(q * c for i in names for q, c in lots[i])
    exit_gain = market * (1.0 - cost) - basis
    liquidation = market * (1.0 - cost) + cash - ledger.quote(stock_gain=exit_gain)
    return AccountResult(
        nav=pd.Series(nav, index=cal, name="nav").loc[cal[pos[0]] :],
        initial=initial,
        liquidation_value=liquidation,
        unrealised_gain=market - basis,
        tax_paid=pd.Series(ledger.paid_by_year, dtype=float).sort_index(),
        loss_pot=ledger.open_loss_pot,
        fees=fees_total,
        dividends=div_total,
        realised_gain=realised_total,
    )
