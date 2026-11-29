import numpy as np
import pandas as pd
import pytest

from momentum_lab.backtest import quarterly_schedule, run_backtest, universe_selections
from momentum_lab.panel import Panel
from momentum_lab.robustness import (
    bootstrap,
    deflated_sharpe,
    deflated_sharpe_table,
    effective_trials,
    expected_max_sharpe,
    path_stats,
    percentile_of,
    probabilistic_sharpe,
    random_portfolios,
    sharpe_moments,
    stationary_bootstrap_indices,
)


def synthetic_panel(n_names=8, seed=1):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2016-01-01", "2019-12-31")
    steps = rng.normal(0.0004, 0.015, (len(cal), n_names))
    return Panel.from_prices(pd.DataFrame(100.0 * np.exp(np.cumsum(steps, axis=0)), index=cal,
                                          columns=[f"S{i}" for i in range(n_names)]))


def test_deflated_sharpe_matches_the_published_example():
    # Bailey & Lopez de Prado (2014): annualised SR 2.5 on 1250 daily returns, skew -3,
    # kurtosis 10, best of 100 trials whose annualised SR variance is 0.5 -> DSR about 0.90.
    hurdle = expected_max_sharpe(100, 0.5 / 250)
    assert hurdle == pytest.approx(0.1132, abs=2e-4)
    dsr = deflated_sharpe(2.5 / np.sqrt(250), 1250, -3.0, 10.0, 100, 0.5 / 250)
    assert dsr == pytest.approx(0.9004, abs=2e-3)


def test_probabilistic_sharpe_basics():
    assert probabilistic_sharpe(0.0, 100, 0.0, 3.0) == pytest.approx(0.5)
    assert probabilistic_sharpe(0.2, 400, 0.0, 3.0) > probabilistic_sharpe(0.2, 100, 0.0, 3.0)
    assert probabilistic_sharpe(0.2, 100, -2.0, 3.0) < probabilistic_sharpe(0.2, 100, 0.0, 3.0)
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(50, 0.01) > expected_max_sharpe(5, 0.01)


def test_sharpe_moments_of_a_normal_sample():
    r = np.random.default_rng(0).normal(0.01, 0.05, 50_000)
    sr, skewness, kurt, n = sharpe_moments(r)
    assert (sr, skewness, kurt, n) == (pytest.approx(0.2, abs=0.01), pytest.approx(0.0, abs=0.05), pytest.approx(3.0, abs=0.1), 50_000)


def test_effective_trials_collapses_identical_strategies():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(size=500))
    assert effective_trials(pd.DataFrame({i: base for i in range(6)})) == pytest.approx(1.0)
    independent = pd.DataFrame(rng.normal(size=(5000, 6)))
    assert effective_trials(independent) == pytest.approx(6.0, abs=0.3)


def test_deflated_sharpe_table_penalises_more_trials():
    rng = np.random.default_rng(5)
    trials = pd.DataFrame(rng.normal(0.004, 0.04, (240, 30)), columns=[f"T{i}" for i in range(30)])
    trials["GOOD"] = rng.normal(0.012, 0.04, 240)
    row = deflated_sharpe_table(trials, ["GOOD"], 12.0).iloc[0]
    assert row["n_trials"] == 31
    assert row["dsr"] < row["psr_vs_zero"]
    assert row["dsr"] <= row["dsr_effective_trials"] + 1e-12  # fewer effective trials, lower hurdle


def test_stationary_bootstrap_blocks_have_the_requested_mean_length():
    idx = stationary_bootstrap_indices(1000, 200, 20.0, np.random.default_rng(0))
    assert idx.shape == (200, 1000) and idx.min() >= 0 and idx.max() < 1000
    continues = (np.diff(idx, axis=1) % 1000 == 1).mean()
    assert continues == pytest.approx(1 - 1 / 20, abs=0.01)
    assert np.unique(idx[:, 0]).size > 100  # starting points are spread over the sample


def test_path_stats_on_a_constant_growth_path():
    idx = pd.bdate_range("2020-01-01", periods=253)
    flat = np.full((1, 252), np.log(1.1) / 252)
    stats = path_stats(flat, idx).iloc[0]
    years = (idx[-1] - idx[0]).days / 365.25
    assert stats["cagr"] == pytest.approx(1.1 ** (1 / years) - 1)
    assert stats["max_dd"] == 0.0
    drop = np.log(np.array([[1.2, 0.5, 1.1]]))
    assert path_stats(drop, idx[:4]).iloc[0]["max_dd"] == pytest.approx(-0.5)


def test_random_portfolio_of_every_name_is_the_equal_weight_universe():
    panel = synthetic_panel()
    schedule = quarterly_schedule(panel.calendar, "2016-07-01")
    rp = random_portfolios(panel, schedule, months=3, n=panel.tr.shape[1], n_sims=3, cost=0.001, seed=0)
    ew = run_backtest(panel.tr, schedule, universe_selections(panel, schedule, 3), cost=0.001)
    for sim in range(3):
        np.testing.assert_allclose(rp.nav[:, sim], ew.nav.to_numpy(), rtol=1e-9)
    assert rp.stats()["cagr"].iloc[0] == pytest.approx((ew.nav.iloc[-1] / 100.0) ** (1 / ((ew.nav.index[-1] - ew.nav.index[0]).days / 365.25)) - 1)


def test_random_portfolios_are_seeded_diverse_and_centred_on_the_universe():
    panel = synthetic_panel(n_names=30, seed=4)
    schedule = quarterly_schedule(panel.calendar, "2016-07-01")
    a = random_portfolios(panel, schedule, 3, 5, 400, 0.0, seed=11)
    b = random_portfolios(panel, schedule, 3, 5, 400, 0.0, seed=11)
    np.testing.assert_array_equal(a.nav, b.nav)
    finals = a.nav[-1]
    assert np.unique(finals.round(6)).size > 390
    ew = run_backtest(panel.tr, schedule, universe_selections(panel, schedule, 3), cost=0.0).nav.iloc[-1]
    assert finals.mean() == pytest.approx(ew, rel=0.03)  # mean of random equal-weight picks
    with pytest.raises(ValueError):
        random_portfolios(panel, schedule, 3, 31, 2, 0.0, seed=0)


def test_bootstrap_intervals_bracket_the_estimate_and_pairs_share_blocks():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2015-01-01", periods=1500)
    common = rng.normal(0.0004, 0.01, 1500)
    navs = pd.DataFrame(
        {
            "A": 100 * np.exp(np.cumsum(common + 0.0004)),  # A is B plus a constant drift
            "B": 100 * np.exp(np.cumsum(common)),
        },
        index=idx,
    )
    ci, diffs = bootstrap(navs, [("A", "B")], n_boot=300, mean_block=10, seed=1)
    assert ((ci["lo"] <= ci["estimate"]) & (ci["estimate"] <= ci["hi"])).all()
    cagr = ci[ci["stat"] == "cagr"].set_index("series")
    assert cagr.loc["A", "hi"] - cagr.loc["A", "lo"] > 0.05  # each series alone is noisy
    d = diffs[diffs["stat"] == "cagr"].iloc[0]
    assert d["p_a_beats_b"] == 1.0  # but the paired difference is pinned down
    assert d["hi"] - d["lo"] < 0.05
    again, _ = bootstrap(navs, [("A", "B")], n_boot=300, mean_block=10, seed=1)
    pd.testing.assert_frame_equal(ci, again)


def test_percentile_of():
    assert percentile_of(2.5, np.array([1.0, 2.0, 3.0, 4.0])) == 0.5
