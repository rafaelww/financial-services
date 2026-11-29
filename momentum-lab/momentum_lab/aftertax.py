"""Lot-level account simulation with after-tax accounting.

This is a second, independent implementation of the portfolio arithmetic: it holds shares,
receives cash dividends and sells tax lots, where the fast engine multiplies total-return
indices. With the tax rate at zero the two must agree, which is the reconciliation the
pipeline reports.

What a `TaxConfig` can express (see `TaxConfig.denmark()` and `TaxConfig.germany()`):
  * a flat rate or two brackets on the year's taxable income, after an allowance;
  * share losses that carry forward and offset later share gains only (Germany) or gains
    and dividends (Denmark, listed shares);
  * FIFO lots or the average purchase price as the cost basis of a partial sale;
  * tax withheld at each event against the year-to-date position, so a later loss refunds
    tax paid earlier that year (a German custodian), or nothing withheld and the year's tax
    paid at the turn of the year out of the portfolio (Denmark);
  * yearly taxation of unrealised gains (Danish equity ETFs, lagerprincip).
Fees are part of the cost basis (buys) and reduce proceeds (sells). Today's rules are
applied to the whole history. Not modelled: foreign dividend withholding and its credit,
church tax, earlier years' rates and thresholds, spouse transfers.
Dividends are reinvested in the paying stock at the ex-date close, free of fees.
The reported value is always net of tax that is owed but not yet paid.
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
    stock_ytd: float = 0.0  # realised (or marked) share gains minus losses this year
    income_ytd: float = 0.0  # dividends this year
    paid_ytd: float = 0.0
    payable: dict[int, float] = field(default_factory=dict)  # assessed, unpaid tax of closed years
    paid_by_year: dict[int, float] = field(default_factory=dict)  # by the year the income arose

    def _tax(self, taxable: float) -> float:
        cfg = self.cfg
        taxable = max(taxable - cfg.allowance, 0.0)
        if cfg.rate_high is None:
            return cfg.rate * taxable
        return cfg.rate * min(taxable, cfg.threshold) + cfg.rate_high * max(taxable - cfg.threshold, 0.0)

    def _due(self, stock_ytd: float, income_ytd: float) -> float:
        if self.cfg.losses_offset_dividends:
            return self._tax(max(stock_ytd + income_ytd - self.loss_pot, 0.0))
        return self._tax(max(stock_ytd - self.loss_pot, 0.0) + income_ytd)

    def roll(self, year: int) -> None:
        """Close out calendar years up to `year`: assess unpaid tax, carry net losses."""
        if self.year is None:
            self.year = year
        while self.year < year:
            if self.cfg.settle == "annual":
                self.payable[self.year] = self._due(self.stock_ytd, self.income_ytd)
            self.loss_pot = self.open_loss_pot
            self.stock_ytd = self.income_ytd = self.paid_ytd = 0.0
            self.year += 1

    def quote(self, stock_gain: float = 0.0, income: float = 0.0) -> float:
        """Cash tax that booking these amounts triggers now; negative is a refund. Nothing
        is due at the event under annual settlement."""
        if self.cfg.settle == "annual":
            return 0.0
        return self._due(self.stock_ytd + stock_gain, self.income_ytd + income) - self.paid_ytd

    def book(self, stock_gain: float = 0.0, income: float = 0.0) -> float:
        tax = self.quote(stock_gain, income)
        self.stock_ytd += stock_gain
        self.income_ytd += income
        if self.cfg.settle == "event":
            self.paid_ytd += tax
            self.paid_by_year[self.year] = self.paid_by_year.get(self.year, 0.0) + tax
        return tax

    def settle(self) -> float:
        """Pay the assessed tax of closed years; returns the cash due."""
        total = sum(self.payable.values())
        for year, amount in self.payable.items():
            self.paid_by_year[year] = self.paid_by_year.get(year, 0.0) + amount
        self.payable = {}
        return total

    def exit_tax(self, stock_gain: float = 0.0) -> float:
        """Everything still to pay if the account closed now with this further gain."""
        return self._due(self.stock_ytd + stock_gain, self.income_ytd) - self.paid_ytd + sum(self.payable.values())

    @property
    def accrued(self) -> float:
        """Tax owed on what has been booked so far but not yet paid."""
        return self.exit_tax(0.0)

    @property
    def open_loss_pot(self) -> float:
        """Loss carry-forward if the year closed now."""
        absorbed = self.stock_ytd + (self.income_ytd if self.cfg.losses_offset_dividends else 0.0)
        return max(self.loss_pot - absorbed, 0.0)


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


def add_lot(lots: list[Lot], shares: float, cost: float, basis: str) -> list[Lot]:
    """Record a purchase. Under the average method the position is one blended lot, so a
    later sale takes its basis from the average purchase price."""
    if basis == "average" and lots:
        held = sum(q for q, _ in lots)
        paid = sum(q * c for q, c in lots)
        return [(held + shares, (paid + shares * cost) / (held + shares))]
    return lots + [(shares, cost)]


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
    nav: pd.Series  # market value of the account, net of all tax paid or owed so far
    initial: float
    liquidation_value: float  # after selling everything on the last day and settling tax
    exit_tax: float  # tax triggered by that final sale
    unrealised_gain: float
    tax_paid: pd.Series  # by the calendar year the income arose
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
    years = cal.year.to_numpy()
    turn = years[1:] != years[:-1]
    year_start = np.concatenate([[False], turn])  # first session of a calendar year
    year_end = np.concatenate([turn, [False]])  # last session of a calendar year
    ledger = TaxLedger(tax)
    lots: dict[int, list[Lot]] = {}
    nav = np.full(len(cal), np.nan)
    cash = initial
    fees_total = div_total = realised_total = 0.0

    def shares_of(i: int) -> float:
        return sum(q for q, _ in lots[i])

    def basis_of(i: int) -> float:
        return sum(q * c for q, c in lots[i])

    for k, p in enumerate(pos):
        ledger.roll(years[p])
        assessed = ledger.settle()  # last year's tax, when it is paid yearly
        target = [col[t] for t in selections[k]]
        names = sorted(set(lots) | set(target))
        held = np.array([shares_of(i) if i in lots else 0.0 for i in names])
        current = held * np.array([price[p, i] if h else 0.0 for i, h in zip(names, held)])
        if np.isnan(price[p, target]).any():
            raise ValueError(f"selected name without a price on {cal[p].date()}")
        weights = np.array([1.0 / len(target) if i in set(target) else 0.0 for i in names])
        gross = cash + current.sum() - assessed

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
                lots[i] = add_lot(lots.get(i, []), d / price[p, i], price[p, i] * (1.0 + cost), tax.basis)
        tax_now = ledger.book(stock_gain=gain)
        cash = gross - fees - tax_now - invest  # zero up to rounding: everything is invested
        fees_total += fees
        realised_total += gain

        names = sorted(lots)
        shares = np.array([shares_of(i) for i in names])
        nxt = pos[k + 1] if k + 1 < len(pos) else end
        last_period = k + 1 == len(pos)
        nav[p] = price[p, names] @ shares + cash - ledger.accrued
        cursor = p
        window = dividend[p + 1 : nxt + 1][:, names]
        event = window.any(axis=1)
        if tax.settle == "annual":
            event |= year_start[p + 1 : nxt + 1]
        if tax.mark_to_market:
            event |= year_end[p + 1 : nxt + 1]
        for r in np.flatnonzero(event):
            t = p + 1 + r
            nav[cursor + 1 : t] = price[cursor + 1 : t][:, names] @ shares + cash - ledger.accrued
            ledger.roll(years[t])
            if year_start[t] and (t < nxt or last_period):  # a rebalance on this day settles itself
                assessed = ledger.settle()
                if assessed > 0:  # raise the cash by trimming every position pro rata
                    market = price[t, names] @ shares
                    frac = assessed / (market * (1.0 - cost))
                    gain = frac * (market * (1.0 - cost) - sum(basis_of(i) for i in names))
                    ledger.book(stock_gain=gain)
                    for i in names:
                        lots[i] = [(q * (1.0 - frac), c) for q, c in lots[i]]
                    shares = shares * (1.0 - frac)
                    fees_total += cost * frac * market
                    realised_total += gain
            for c in np.flatnonzero(window[r]):
                i = names[c]
                gross_div = shares[c] * window[r, c]
                net = gross_div - ledger.book(income=gross_div)
                lots[i] = add_lot(lots[i], net / price[t, i], price[t, i], tax.basis)
                shares[c] += net / price[t, i]
                div_total += gross_div
            if tax.mark_to_market and year_end[t]:  # taxed on the year's change in value
                for c, i in enumerate(names):
                    ledger.book(stock_gain=shares[c] * price[t, i] - basis_of(i))
                    lots[i] = [(shares[c], price[t, i])]
            nav[t] = price[t, names] @ shares + cash - ledger.accrued
            cursor = t
        nav[cursor + 1 : nxt + 1] = price[cursor + 1 : nxt + 1][:, names] @ shares + cash - ledger.accrued

    names = sorted(lots)
    ledger.roll(years[end])
    market = sum(shares_of(i) * price[end, i] for i in names)
    basis = sum(basis_of(i) for i in names)
    owed = ledger.accrued
    closing = ledger.exit_tax(market * (1.0 - cost) - basis)
    return AccountResult(
        nav=pd.Series(nav, index=cal, name="nav").loc[cal[pos[0]] :],
        initial=initial,
        liquidation_value=market * (1.0 - cost) + cash - closing,
        exit_tax=closing - owed,
        unrealised_gain=market - basis,
        tax_paid=pd.Series(ledger.paid_by_year, dtype=float).sort_index(),
        loss_pot=ledger.open_loss_pot,
        fees=fees_total,
        dividends=div_total,
        realised_gain=realised_total,
    )
