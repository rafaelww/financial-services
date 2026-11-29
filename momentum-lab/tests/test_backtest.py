import numpy as np
import pandas as pd
import pytest

from momentum_lab.backtest import (
    Rebalance,
    lookback_anchor,
    momentum_scores,
    momentum_selections,
    pick,
    post_cost_value,
    quarterly_schedule,
    run_backtest,
)
from momentum_lab.metrics import drawdown, perf_stats
from momentum_lab.panel import Panel

CAL = pd.bdate_range("2019-06-03", "2020-12-31")


def flat(value=100.0):
    return pd.Series(value, index=CAL)


def test_schedule_signals_on_quarter_end_and_trades_next_session():
    schedule = quarterly_schedule(CAL, "2019-10-01")
    assert schedule[0] == Rebalance(pd.Timestamp("2019-09-30"), pd.Timestamp("2019-10-01"))
    assert [r.signal_date for r in schedule[1:3]] == [pd.Timestamp("2019-12-31"), pd.Timestamp("2020-03-31")]
    for reb in schedule:
        assert reb.exec_date == CAL[CAL.get_loc(reb.signal_date) + 1]


def test_schedule_leaves_out_a_quarter_without_an_execution_session():
    # The calendar ends on the last session of Q4 2020: its signal exists, its fill does not.
    schedule = quarterly_schedule(CAL, "2019-10-01")
    assert schedule[-1].signal_date == pd.Timestamp("2020-09-30")
    assert quarterly_schedule(CAL, "2019-10-02")[0].signal_date == pd.Timestamp("2019-12-31")


def test_lookback_anchor_falls_back_to_the_prior_session():
    # 2020-03-31 minus three months is 2019-12-31; minus six months is 2019-09-30.
    assert lookback_anchor(CAL, pd.Timestamp("2020-03-31"), 3) == pd.Timestamp("2019-12-31")
    weekend_target = pd.Timestamp("2020-05-29")  # minus 3 months = Sat 2020-02-29
    assert lookback_anchor(CAL, weekend_target, 3) == pd.Timestamp("2020-02-28")
    assert lookback_anchor(CAL, CAL[5], 3) is None


def test_pick_ranks_both_sides_and_breaks_ties_alphabetically():
    scores = pd.Series({"B": 0.1, "A": 0.1, "C": 0.5, "D": -0.2})
    assert pick(scores, "winners", 2) == ["C", "A"]
    assert pick(scores, "losers", 2) == ["D", "A"]
    with pytest.raises(ValueError):
        pick(scores, "middle", 2)


def test_scores_use_only_prices_up_to_the_signal_date():
    signal = pd.Timestamp("2019-12-31")
    up = flat().copy()
    up.loc["2019-11-01":] = 130.0
    late = flat().copy()
    late.loc["2020-01-01":] = 500.0  # jumps the day after the signal
    panel = Panel.from_prices(pd.DataFrame({"UP": up, "LATE": late}))
    scores = momentum_scores(panel, signal, 3)
    assert scores["UP"] == pytest.approx(0.30)
    assert scores["LATE"] == pytest.approx(0.0)


def test_a_name_bought_at_the_execution_close_does_not_earn_that_day():
    schedule = quarterly_schedule(CAL, "2020-01-01")[:1]
    a = flat().copy()
    a.loc["2019-11-01":] = 120.0
    a.loc[schedule[0].exec_date :] = 180.0  # +50% on the execution day itself
    a.loc["2020-02-03":] = 198.0  # +10% later in the holding period
    panel = Panel.from_prices(pd.DataFrame({"A": a, "B": flat()}))
    sel = momentum_selections(panel, schedule, 3, 1, "winners")
    assert sel == [["A"]]
    nav = run_backtest(panel.tr, schedule, sel, cost=0.0).nav
    assert nav.iloc[0] == pytest.approx(100.0)
    assert nav.iloc[-1] == pytest.approx(110.0)


def test_costs_are_charged_on_traded_value_and_paid_from_the_portfolio():
    c = 0.001
    schedule = quarterly_schedule(CAL, "2019-10-01")[:2]
    a = flat().copy()
    a.loc[schedule[1].exec_date :] = 200.0
    tr = pd.DataFrame({"A": a, "B": flat(50.0)})
    result = run_backtest(tr, schedule, [["A"], ["B"]], cost=c)
    first = 100.0 / (1.0 + c)  # v = 100 - c * v
    assert result.nav.loc[schedule[0].exec_date] == pytest.approx(first)
    before = 2.0 * first
    after = before * (1.0 - c) / (1.0 + c)  # sell everything, buy what is left
    assert result.nav.loc[schedule[1].exec_date] == pytest.approx(after)
    assert result.turnover.iloc[1] == pytest.approx((before + after) / before)
    assert result.costs.sum() == pytest.approx(100.0 - first + before - after)


def test_post_cost_value_satisfies_its_own_equation():
    current = np.array([40.0, 60.0, 0.0])
    weights = np.array([0.0, 0.5, 0.5])
    v = post_cost_value(100.0, current, weights, 0.01)
    assert v == pytest.approx(100.0 - 0.01 * np.abs(v * weights - current).sum())


def test_equal_weight_then_buy_and_hold_drift():
    schedule = quarterly_schedule(CAL, "2019-10-01")[:1]
    a = flat().copy()
    a.loc["2020-06-01":] = 300.0
    nav = run_backtest(pd.DataFrame({"A": a, "B": flat()}), schedule, [["A", "B"]], cost=0.0).nav
    assert nav.iloc[-1] == pytest.approx(200.0)  # 50 -> 150 plus 50 unchanged, no rebalancing


def test_eligibility_needs_a_traded_history_not_just_a_price():
    signal = pd.Timestamp("2019-12-31")
    tr = pd.DataFrame({"LIVE": flat(), "STALE": flat(), "NEW": flat()})
    tr.loc[: "2019-11-15", "NEW"] = np.nan  # listed inside the lookback
    bars = tr.notna()
    traded = bars.copy()
    traded.loc["2019-10-15":"2019-12-15", "STALE"] = False  # quoted but never traded
    panel = Panel(tr=tr, px=tr, div=tr * 0, bars=bars, traded=traded, bench=pd.DataFrame(index=CAL),
                  fx=pd.Series(1.0, index=CAL), flags=pd.DataFrame())
    ok = panel.eligible(signal, 3)
    assert ok.to_dict() == {"LIVE": True, "STALE": False, "NEW": False}
    assert not panel.eligible(CAL[3], 3).any()  # lookback reaches before the data


def test_perf_stats_on_a_known_path():
    idx = pd.bdate_range("2020-01-01", "2022-01-01")
    nav = pd.Series(np.linspace(100.0, 121.0, len(idx)), index=idx)
    stats = perf_stats(nav)
    years = (idx[-1] - idx[0]).days / 365.25
    assert stats["cagr"] == pytest.approx(1.21 ** (1 / years) - 1)
    assert stats["max_dd"] == 0.0
    dipped = pd.Series([100.0, 120.0, 90.0, 130.0], index=idx[:4])
    assert drawdown(dipped).min() == pytest.approx(-0.25)
