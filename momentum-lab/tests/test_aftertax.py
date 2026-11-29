import numpy as np
import pandas as pd
import pytest

from momentum_lab.aftertax import TaxLedger, add_lot, fifo_sell, run_account
from momentum_lab.backtest import Rebalance, quarterly_schedule, run_backtest
from momentum_lab.config import TaxConfig
from momentum_lab.panel import total_return_index

TAX = TaxConfig(rate=0.25, allowance=1000.0)
NO_TAX = TaxConfig(rate=0.0, allowance=0.0)
CAL = pd.bdate_range("2020-01-01", "2023-12-29")


def reb(day):
    day = pd.Timestamp(day)
    return Rebalance(CAL[CAL.get_loc(day) - 1], day)


def step_prices(levels: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Prices that hold a level from each given date on."""
    out = {}
    for name, steps in levels.items():
        s = pd.Series(np.nan, index=CAL)
        for day, level in steps.items():
            s.loc[day:] = level
        out[name] = s
    return pd.DataFrame(out)


def test_ledger_taxes_gains_above_the_allowance():
    ledger = TaxLedger(TAX)
    ledger.roll(2020)
    assert ledger.book(stock_gain=600.0) == 0.0
    assert ledger.book(stock_gain=1400.0) == pytest.approx(0.25 * 1000.0)
    assert ledger.book(income=400.0) == pytest.approx(0.25 * 400.0)


def test_ledger_refunds_tax_when_a_loss_follows_in_the_same_year():
    ledger = TaxLedger(TAX)
    ledger.roll(2020)
    paid = ledger.book(stock_gain=5000.0)
    assert paid == pytest.approx(1000.0)
    assert ledger.book(stock_gain=-3000.0) == pytest.approx(-750.0)
    assert ledger.book(stock_gain=-9000.0) == pytest.approx(-250.0)  # never more than was paid
    assert ledger.open_loss_pot == pytest.approx(7000.0)


def test_ledger_carries_share_losses_forward_and_uses_them_before_the_allowance():
    ledger = TaxLedger(TAX)
    ledger.roll(2020)
    ledger.book(stock_gain=-10_000.0)
    ledger.roll(2022)  # a year without events in between
    assert ledger.loss_pot == pytest.approx(10_000.0)
    assert ledger.book(stock_gain=4000.0) == 0.0
    assert ledger.book(stock_gain=8000.0) == pytest.approx(0.25 * (2000.0 - 1000.0))
    ledger.roll(2023)
    assert ledger.loss_pot == 0.0


def test_share_losses_do_not_shelter_dividends():
    ledger = TaxLedger(TAX)
    ledger.roll(2020)
    ledger.book(stock_gain=-50_000.0)
    assert ledger.book(income=5000.0) == pytest.approx(0.25 * 4000.0)


def test_fifo_sells_oldest_lots_first():
    lots = [(10.0, 100.0), (10.0, 150.0)]
    basis, rest = fifo_sell(lots, 15.0)
    assert basis == pytest.approx(10 * 100.0 + 5 * 150.0)
    assert rest == [(5.0, 150.0)]
    assert fifo_sell(lots, 20.0) == (pytest.approx(2500.0), [])
    with pytest.raises(ValueError):
        fifo_sell(lots, 21.0)


def test_round_trips_through_gain_loss_pot_and_exit():
    px = step_prices(
        {
            "A": {"2020-01-01": 100.0, "2020-07-01": 150.0, "2022-04-01": 180.0},
            "B": {"2020-01-01": 50.0, "2021-04-01": 40.0},
        }
    )
    schedule = [reb("2020-01-02"), reb("2020-07-01"), reb("2021-04-01"), reb("2022-04-01")]
    selections = [["A"], ["B"], ["A"], ["B"]]
    acct = run_account(px, px * 0.0, schedule, selections, cost=0.0, tax=TAX, initial=100_000.0)

    after_gain = 150_000.0 - 0.25 * (50_000.0 - 1000.0)  # 137,750
    assert acct.nav.loc["2020-07-01"] == pytest.approx(after_gain)
    after_loss = after_gain * 0.8  # B falls 50 -> 40: a 27,550 loss, no tax, no refund (new year)
    assert acct.nav.loc["2021-04-01"] == pytest.approx(after_loss)
    gain_2022 = after_loss * 0.2  # A 150 -> 180: 22,040, fully absorbed by the loss pot
    assert acct.nav.loc["2022-04-01"] == pytest.approx(after_loss + gain_2022)
    assert acct.tax_paid.to_dict() == {2020: pytest.approx(12_250.0), 2021: 0.0, 2022: 0.0}
    assert acct.loss_pot == pytest.approx(27_550.0 - 22_040.0)
    assert acct.liquidation_value == pytest.approx(acct.nav.iloc[-1])  # B flat since purchase
    assert acct.realised_gain == pytest.approx(50_000.0 - 27_550.0 + 22_040.0)


def test_partial_sale_realises_only_the_trimmed_shares():
    px = step_prices({"A": {"2020-01-01": 100.0, "2020-07-01": 300.0}, "B": {"2020-01-01": 100.0}})
    schedule = [reb("2020-01-02"), reb("2020-07-01")]
    acct = run_account(px, px * 0.0, schedule, [["A", "B"], ["A", "B"]], cost=0.0, tax=TaxConfig(0.25, 0.0), initial=100_000.0)
    # A: 500 shares worth 150,000, B worth 50,000. Trim A to half of what is left after tax:
    # sell s shares at 300 with basis 100 -> tax 0.25 * 200 * s; target (200,000 - 50 s) / 2 = 150,000 - 300 s.
    sold = 50_000.0 / 275.0
    assert acct.tax_paid.sum() == pytest.approx(50.0 * sold)
    assert acct.nav.loc["2020-07-01"] == pytest.approx(200_000.0 - 50.0 * sold)
    assert acct.unrealised_gain == pytest.approx((500.0 - sold) * 200.0)


def test_dividends_are_taxed_and_the_net_amount_reinvested():
    px = step_prices({"A": {"2020-01-01": 100.0}})
    div = px * 0.0
    div.loc["2020-03-02", "A"] = 2.0
    acct = run_account(px, div, [reb("2020-01-02")], [["A"]], cost=0.0, tax=TaxConfig(0.25, 0.0), initial=100_000.0)
    assert acct.dividends == pytest.approx(2000.0)
    assert acct.nav.loc["2020-02-28"] == pytest.approx(100_000.0)
    assert acct.nav.iloc[-1] == pytest.approx(101_500.0)
    assert acct.liquidation_value == pytest.approx(101_500.0)  # reinvested lots carry no gain


def test_fees_enter_the_cost_basis_and_reduce_proceeds():
    px = step_prices({"A": {"2020-01-01": 100.0, "2020-07-01": 200.0}})
    c = 0.01
    acct = run_account(px, px * 0.0, [reb("2020-01-02")], [["A"]], cost=c, tax=TaxConfig(0.25, 0.0), initial=101_000.0)
    shares = 1000.0  # 100,000 of stock plus 1,000 of fees
    assert acct.nav.loc["2020-01-02"] == pytest.approx(100_000.0)
    gain = shares * 200.0 * (1 - c) - shares * 100.0 * (1 + c)
    assert acct.liquidation_value == pytest.approx(shares * 200.0 * (1 - c) - 0.25 * gain)


def test_lot_engine_reproduces_the_fast_engine_when_tax_is_zero():
    rng = np.random.default_rng(3)
    cal = pd.bdate_range("2015-01-01", "2019-12-31")
    names = [f"S{i}" for i in range(12)]
    px = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, (len(cal), len(names))), axis=0)), index=cal, columns=names)
    div = pd.DataFrame(0.0, index=cal, columns=names)
    for name in names:
        days = rng.choice(len(cal) - 1, size=12, replace=False) + 1
        div.iloc[days, div.columns.get_loc(name)] = px[name].iloc[days] * rng.uniform(0.002, 0.03, 12)
    tr = pd.DataFrame({n: total_return_index(px[n], div[n]) for n in names})
    schedule = quarterly_schedule(cal, "2015-04-01")
    selections = [list(rng.choice(names, size=4, replace=False)) for _ in schedule]
    fast = run_backtest(tr, schedule, selections, cost=0.001, initial=100.0)
    lots = run_account(px, div, schedule, selections, cost=0.001, tax=NO_TAX, initial=250_000.0)
    np.testing.assert_allclose(lots.nav / 250_000.0, fast.nav / 100.0, rtol=1e-9)
    taxed = run_account(px, div, schedule, selections, cost=0.001, tax=TAX, initial=250_000.0)
    assert taxed.nav.iloc[-1] < lots.nav.iloc[-1]
    assert taxed.liquidation_value <= taxed.nav.iloc[-1]


# --- Danish rules: brackets, average cost, yearly settlement, mark-to-market ------------------

DK = TaxConfig.denmark()


def test_denmark_preset_matches_the_published_2026_rules():
    assert (DK.rate, DK.rate_high) == (0.27, 0.42)
    assert DK.threshold * 7.46038 == pytest.approx(79_400.0)
    assert (DK.basis, DK.settle, DK.losses_offset_dividends, DK.mark_to_market) == ("average", "annual", True, False)
    assert DK.for_fund().mark_to_market
    assert TaxConfig.germany().for_fund().rate == pytest.approx(0.26375 * 0.7)
    with pytest.raises(ValueError):
        TaxConfig(basis="lifo")


def test_two_bracket_tax_and_losses_that_also_shelter_dividends():
    cfg = TaxConfig(rate=0.27, rate_high=0.42, threshold=10_000.0, losses_offset_dividends=True)
    ledger = TaxLedger(cfg)
    ledger.roll(2020)
    assert ledger.book(stock_gain=6000.0) == pytest.approx(0.27 * 6000.0)
    assert ledger.book(income=9000.0) == pytest.approx(0.27 * 4000.0 + 0.42 * 5000.0)
    ledger.roll(2021)
    ledger.book(stock_gain=-5000.0)
    assert ledger.book(income=3000.0) == 0.0  # the loss absorbs the dividend
    ledger.roll(2022)
    assert ledger.loss_pot == pytest.approx(2000.0)
    assert ledger.book(income=2500.0) == pytest.approx(0.27 * 500.0)


def test_average_cost_basis_reproduces_the_tax_agency_example():
    # skat.dk: 50 shares bought at 1,000 and 50 at 2,000; 25 sold at 1,800 -> gain 7,500.
    lots = add_lot(add_lot([], 50.0, 1000.0, "average"), 50.0, 2000.0, "average")
    basis, rest = fifo_sell(lots, 25.0)
    assert 25 * 1800.0 - basis == pytest.approx(7500.0)
    assert rest == [(75.0, 1500.0)]
    fifo_basis, _ = fifo_sell(add_lot(add_lot([], 50.0, 1000.0, "fifo"), 50.0, 2000.0, "fifo"), 25.0)
    assert 25 * 1800.0 - fifo_basis == pytest.approx(20_000.0)


def test_yearly_settlement_defers_the_payment_but_not_the_liability():
    px = step_prices({"A": {"2020-01-01": 100.0, "2020-07-01": 150.0}, "B": {"2020-01-01": 50.0, "2020-10-01": 55.0}})
    schedule = [reb("2020-01-02"), reb("2020-07-01"), reb("2021-01-01")]
    selections = [["A"], ["B"], ["B"]]
    yearly = run_account(px, px * 0.0, schedule, selections, 0.0, TaxConfig(rate=0.25, settle="annual"), 100_000.0)
    at_sale = run_account(px, px * 0.0, schedule, selections, 0.0, TaxConfig(rate=0.25), 100_000.0)

    # The 12,500 owed on A stays invested in B until the turn of the year, but the reported
    # value already carries it as a liability.
    assert yearly.nav.loc["2020-07-01"] == pytest.approx(137_500.0)
    assert yearly.nav.loc["2020-12-31"] == pytest.approx(150_000.0 * 1.1 - 12_500.0)
    assert at_sale.nav.loc["2020-12-31"] == pytest.approx(137_500.0 * 1.1)
    # Paying it in January means selling 12,500 of B, bought at 50 and now 55.
    new_year_gain = 12_500.0 * (1 - 50.0 / 55.0)
    assert yearly.nav.loc["2021-01-01"] == pytest.approx(165_000.0 - 12_500.0 - 0.25 * new_year_gain)
    assert yearly.tax_paid[2020] == pytest.approx(12_500.0)
    assert yearly.tax_paid[2021] == pytest.approx(0.25 * new_year_gain)  # paid a year later in turn
    assert yearly.liquidation_value > at_sale.liquidation_value


def test_yearly_tax_on_a_buy_and_hold_account_is_raised_by_trimming_the_position():
    px = step_prices({"A": {"2020-01-01": 100.0}})
    div = px * 0.0
    div.loc["2020-03-02", "A"] = 2.0
    acct = run_account(px, div, [reb("2020-01-02")], [["A"]], 0.0, TaxConfig(rate=0.25, settle="annual"), 100_000.0)
    assert acct.nav.loc["2020-03-02"] == pytest.approx(102_000.0 - 500.0)  # reinvested gross, tax owed
    assert acct.nav.loc["2021-01-04"] == pytest.approx(101_500.0)  # paid by selling 5 shares
    assert acct.tax_paid.to_dict() == {2020: pytest.approx(500.0), 2021: 0.0, 2022: 0.0}
    assert acct.liquidation_value == pytest.approx(101_500.0)


def test_mark_to_market_taxes_each_year_and_carries_a_loss_year():
    cal = CAL[CAL <= "2022-06-30"]
    px = step_prices({"F": {"2020-01-01": 100.0, "2020-12-01": 120.0, "2021-12-01": 108.0, "2022-03-01": 129.6}}).loc[cal]
    fund = TaxConfig(rate=0.25, settle="annual", basis="average", losses_offset_dividends=True, mark_to_market=True)
    acct = run_account(px, px * 0.0, [reb("2020-01-02")], [["F"]], 0.0, fund, 100_000.0)
    assert acct.nav.loc["2020-12-31"] == pytest.approx(120_000.0 - 5000.0)  # taxed without selling
    assert acct.nav.loc["2021-01-01"] == pytest.approx(115_000.0)  # paid from the position
    assert acct.nav.loc["2021-12-31"] == pytest.approx(103_500.0)  # -10%: an 11,500 loss, no tax
    assert acct.nav.iloc[-1] == pytest.approx(124_200.0)
    assert acct.exit_tax == pytest.approx(0.25 * (20_700.0 - 11_500.0))
    assert acct.liquidation_value == pytest.approx(124_200.0 - 2300.0)
    assert acct.tax_paid.to_dict() == {2020: pytest.approx(5000.0), 2021: 0.0}


def test_danish_machinery_without_tax_still_reproduces_the_fast_engine():
    rng = np.random.default_rng(8)
    cal = pd.bdate_range("2015-01-01", "2019-12-31")
    names = [f"S{i}" for i in range(10)]
    px = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, (len(cal), len(names))), axis=0)), index=cal, columns=names)
    div = pd.DataFrame(0.0, index=cal, columns=names)
    for name in names:
        days = rng.choice(len(cal) - 1, size=10, replace=False) + 1
        div.iloc[days, div.columns.get_loc(name)] = px[name].iloc[days] * rng.uniform(0.002, 0.03, 10)
    tr = pd.DataFrame({n: total_return_index(px[n], div[n]) for n in names})
    schedule = quarterly_schedule(cal, "2015-04-01")
    selections = [list(rng.choice(names, size=4, replace=False)) for _ in schedule]
    fast = run_backtest(tr, schedule, selections, cost=0.001, initial=100.0)
    untaxed = TaxConfig(rate=0.0, rate_high=0.0, threshold=1000.0, losses_offset_dividends=True, basis="average", settle="annual")
    lots = run_account(px, div, schedule, selections, cost=0.001, tax=untaxed, initial=250_000.0)
    np.testing.assert_allclose(lots.nav / 250_000.0, fast.nav / 100.0, rtol=1e-9)

    danish = run_account(px, div, schedule, selections, cost=0.001, tax=DK, initial=250_000.0)
    german = run_account(px, div, schedule, selections, cost=0.001, tax=TaxConfig.germany(), initial=250_000.0)
    assert danish.liquidation_value < lots.liquidation_value and german.liquidation_value < lots.liquidation_value
    assert (danish.nav <= lots.nav + 1e-6).all()
