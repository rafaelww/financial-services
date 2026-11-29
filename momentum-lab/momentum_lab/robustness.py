"""Robustness suite: random portfolios, bootstrap confidence intervals, deflated Sharpe ratio.

Each test asks a different question of the same backtest:
  * random portfolios - would picking names blindly from the same (survivorship-biased)
    universe, on the same schedule and at the same costs, have done as well?
  * stationary bootstrap - how wide is the uncertainty around each statistic, given
    that returns are autocorrelated and fat-tailed?
  * deflated Sharpe ratio - does the Sharpe ratio survive the number of variants tried?
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from .backtest import Rebalance

EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------- random portfolios


@dataclass
class RandomPortfolios:
    nav: np.ndarray  # sessions x simulations
    index: pd.DatetimeIndex
    initial: float

    def stats(self) -> pd.DataFrame:
        return path_stats(np.diff(np.log(self.nav), axis=0).T, self.index, self.nav[-1] / self.initial)


def random_portfolios(
    panel,
    schedule: list[Rebalance],
    months: int,
    n: int,
    n_sims: int,
    cost: float,
    seed: int,
    initial: float = 100.0,
) -> RandomPortfolios:
    """Equal-weight `n` names drawn uniformly from the eligible set at every rebalance.

    Same calendar, same eligibility rule, same cost model (exact, on drifted weights) as the
    strategy, so the only thing removed is the ranking.
    """
    rng = np.random.default_rng(seed)
    cal = panel.calendar
    prices = panel.tr.to_numpy(dtype=float)
    n_names = prices.shape[1]
    pos = cal.get_indexer([r.exec_date for r in schedule])
    nav = np.full((len(cal), n_sims), np.nan)
    value = np.full(n_sims, initial)
    current = np.zeros((n_sims, n_names))  # value held per name, per simulation
    rows = np.arange(n_sims)[:, None]
    for k, (p, reb) in enumerate(zip(pos, schedule)):
        pool = np.flatnonzero(panel.eligible(reb.signal_date, months).to_numpy())
        if len(pool) < n:
            raise ValueError(f"only {len(pool)} eligible names on {reb.signal_date.date()}")
        draw = pool[np.argsort(rng.random((n_sims, len(pool))), axis=1)[:, :n]]
        weights = np.zeros((n_sims, n_names))
        weights[rows, draw] = 1.0 / n
        after = value.copy()
        for _ in range(8):  # fees come out of the portfolio; converges in a few steps
            after = value - cost * np.abs(after[:, None] * weights - current).sum(axis=1)
        nxt = pos[k + 1] if k + 1 < len(pos) else len(cal) - 1
        base = np.nan_to_num(prices[p])
        rel = np.nan_to_num(prices[p : nxt + 1]) / np.where(base > 0, base, 1.0)
        nav[p : nxt + 1] = rel @ weights.T * after
        current = weights * after[:, None] * rel[-1]
        value = current.sum(axis=1)
    return RandomPortfolios(nav[pos[0] :], cal[pos[0] :], initial)


def path_stats(log_returns: np.ndarray, index: pd.DatetimeIndex, growth: np.ndarray | None = None) -> pd.DataFrame:
    """CAGR, volatility, Sharpe and maximum drawdown for each row of daily log returns."""
    years = (index[-1] - index[0]).days / 365.25
    ppy = log_returns.shape[1] / years
    simple = np.expm1(log_returns)
    vol = simple.std(axis=1, ddof=1) * np.sqrt(ppy)
    total = log_returns.sum(axis=1) if growth is None else np.log(growth)
    cum = np.cumsum(log_returns, axis=1)
    peak = np.maximum.accumulate(np.maximum(cum, 0.0), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = simple.mean(axis=1) * ppy / vol
    return pd.DataFrame(
        {"cagr": np.expm1(total / years), "vol": vol, "sharpe": sharpe, "max_dd": np.expm1(cum - peak).min(axis=1)}
    )


def percentile_of(value: float, sample: np.ndarray) -> float:
    """Share of the sample that lies below `value`."""
    return float((np.asarray(sample) < value).mean())


# --------------------------------------------------------------------------- bootstrap


def stationary_bootstrap_indices(n_obs: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano resampling: blocks of geometric length, wrapping around the sample."""
    jump = rng.random((n_boot, n_obs)) < 1.0 / mean_block
    jump[:, 0] = True
    starts = rng.integers(0, n_obs, size=(n_boot, n_obs))
    step = np.arange(n_obs)
    last_jump = np.maximum.accumulate(np.where(jump, step, 0), axis=1)
    base = np.take_along_axis(starts, last_jump, axis=1)
    return ((base + step - last_jump) % n_obs).astype(np.int32)


def bootstrap(
    navs: pd.DataFrame,
    pairs: list[tuple[str, str]],
    n_boot: int,
    mean_block: float,
    seed: int,
    level: float = 0.95,
    chunk: int = 250,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Confidence intervals per series, and for the difference within each (a, b) pair.

    All series are resampled with the same blocks, so pair differences keep the
    cross-correlation between the two paths.
    """
    navs = navs.dropna()
    logret = np.diff(np.log(navs.to_numpy()), axis=0)
    index = navs.index
    rng = np.random.default_rng(seed)
    draws: dict[str, list[pd.DataFrame]] = {c: [] for c in navs.columns}
    for start in range(0, n_boot, chunk):
        idx = stationary_bootstrap_indices(len(logret), min(chunk, n_boot - start), mean_block, rng)
        for j, name in enumerate(navs.columns):
            draws[name].append(path_stats(logret[:, j][idx], index))
    boot = {name: pd.concat(parts, ignore_index=True) for name, parts in draws.items()}
    point = {name: path_stats(logret[:, j][None, :], index).iloc[0] for j, name in enumerate(navs.columns)}
    lo, hi = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0

    rows = []
    for name in navs.columns:
        for stat in ("cagr", "vol", "sharpe", "max_dd"):
            rows.append(
                {
                    "series": name,
                    "stat": stat,
                    "estimate": point[name][stat],
                    "lo": boot[name][stat].quantile(lo),
                    "hi": boot[name][stat].quantile(hi),
                }
            )
    diffs = []
    for a, b in pairs:
        for stat in ("cagr", "sharpe"):
            d = boot[a][stat] - boot[b][stat]
            diffs.append(
                {
                    "a": a,
                    "b": b,
                    "stat": stat,
                    "estimate": point[a][stat] - point[b][stat],
                    "lo": d.quantile(lo),
                    "hi": d.quantile(hi),
                    "p_a_beats_b": float((d > 0).mean()),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(diffs)


# --------------------------------------------------------------------------- deflated Sharpe


def sharpe_moments(returns: np.ndarray) -> tuple[float, float, float, int]:
    """Per-period Sharpe ratio, skewness, (non-excess) kurtosis and sample size."""
    r = np.asarray(returns, dtype=float)
    return (
        float(r.mean() / r.std(ddof=1)),
        float(skew(r)),
        float(kurtosis(r, fisher=False)),
        len(r),
    )


def probabilistic_sharpe(sr: float, n_obs: int, skewness: float, kurt: float, sr_ref: float = 0.0) -> float:
    """P(true Sharpe > sr_ref) given the estimate and the shape of the returns
    (Bailey & Lopez de Prado 2012). All Sharpe ratios are per period, not annualised."""
    spread = np.sqrt(1.0 - skewness * sr + (kurt - 1.0) / 4.0 * sr**2)
    return float(norm.cdf((sr - sr_ref) * np.sqrt(n_obs - 1.0) / spread))


def expected_max_sharpe(n_trials: float, sr_variance: float) -> float:
    """Sharpe ratio the best of `n_trials` skill-less strategies is expected to show."""
    if n_trials <= 1:
        return 0.0
    return float(
        np.sqrt(sr_variance)
        * (
            (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_trials)
            + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        )
    )


def deflated_sharpe(
    sr: float, n_obs: int, skewness: float, kurt: float, n_trials: float, sr_variance: float
) -> float:
    """Probabilistic Sharpe ratio against the expected maximum over the trials
    (Bailey & Lopez de Prado 2014)."""
    return probabilistic_sharpe(sr, n_obs, skewness, kurt, expected_max_sharpe(n_trials, sr_variance))


def effective_trials(returns: pd.DataFrame) -> float:
    """Trials discounted for their correlation: rho + (1 - rho) * N, rho the mean pairwise
    correlation (the interpolation suggested by Bailey & Lopez de Prado)."""
    n = returns.shape[1]
    if n < 2:
        return float(n)
    corr = returns.corr().to_numpy()
    rho = float(np.clip((corr.sum() - n) / (n * (n - 1)), 0.0, 1.0))  # never more than n trials
    return rho + (1.0 - rho) * n


def deflated_sharpe_table(trial_returns: pd.DataFrame, selected: list[str], periods_per_year: float) -> pd.DataFrame:
    """Deflated Sharpe for the selected strategies, with the whole grid as the set of trials.

    `trial_returns` holds one column of periodic returns per variant tried. The benchmark
    Sharpe is the expected maximum under the null, from the dispersion of the trials' Sharpe
    ratios and the (correlation-adjusted) number of trials.
    """
    moments = {c: sharpe_moments(trial_returns[c].dropna().to_numpy()) for c in trial_returns}
    sr_variance = float(np.var([m[0] for m in moments.values()], ddof=1))
    n_trials = trial_returns.shape[1]
    n_eff = effective_trials(trial_returns)
    rows = []
    for name in selected:
        sr, sk, ku, n_obs = moments[name]
        rows.append(
            {
                "series": name,
                "sharpe_ann": sr * np.sqrt(periods_per_year),
                "skew": sk,
                "kurtosis": ku,
                "n_obs": n_obs,
                "psr_vs_zero": probabilistic_sharpe(sr, n_obs, sk, ku),
                "expected_max_sharpe_ann": expected_max_sharpe(n_trials, sr_variance) * np.sqrt(periods_per_year),
                "dsr": deflated_sharpe(sr, n_obs, sk, ku, n_trials, sr_variance),
                "dsr_effective_trials": deflated_sharpe(sr, n_obs, sk, ku, n_eff, sr_variance),
                "n_trials": n_trials,
                "n_effective": n_eff,
            }
        )
    return pd.DataFrame(rows)
