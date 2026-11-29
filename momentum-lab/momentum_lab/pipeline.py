"""The steps behind the command line. Each one computes its tables and writes its outputs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .aftertax import run_account
from .backtest import (
    BacktestResult,
    Rebalance,
    buy_and_hold,
    momentum_selections,
    quarterly_schedule,
    run_backtest,
    universe_selections,
)
from .config import Config, Strategy, TaxConfig
from .data import PriceStore, update_all, update_fx
from .live import current_holdings, rebalance_preview, signal_status, sync_ledger
from .metrics import monthly_returns, perf_stats, stats_table, years_between
from .panel import Panel, build_panel
from .robustness import bootstrap, deflated_sharpe_table, percentile_of, random_portfolios
from .universe import load_universe

EW_NAME = "Equal-weight universe"
TAX_NOTES = {  # (strategies, benchmarks) as described under the after-tax chart
    "dk": (
        "27% on the first EUR {threshold:,.0f} of yearly share income (the DKK progression threshold) and 42% "
        "above, average purchase price as cost basis, losses carried forward against gains and dividends, tax "
        "paid at the turn of each year (today's Danish rules applied to the whole history)",
        "held as an equity ETF, taxed every year on its change in value (lagerprincip)",
    ),
    "de": (
        "{rate:.3%} on realised gains and dividends, EUR {allowance:,.0f} yearly allowance, share-loss pot "
        "carried forward (today's German rules applied to the whole history)",
        "held as a fund with 30% partial exemption, taxed on distributions and at exit",
    ),
}


@dataclass
class Run:
    cfg: Config
    panel: Panel
    schedule: list[Rebalance]
    selections: dict[str, list[list[str]]]
    results: dict[str, BacktestResult]
    benchmarks: dict[str, pd.Series]
    labels: dict[str, str]

    @property
    def navs(self) -> dict[str, pd.Series]:
        return {**{k: r.nav for k, r in self.results.items()}, **self.benchmarks}

    @property
    def years(self) -> float:
        return years_between(next(iter(self.results.values())).nav.index)


def step_update(cfg: Config, progress=print) -> pd.DataFrame:
    """Refresh FX and every symbol; raise if the result is too broken to build on."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    universe = load_universe(cfg.universe_file)
    symbols = universe["ticker"].tolist() + list(cfg.benchmarks.values())
    fx = update_fx(cfg.data_dir)
    progress(f"FX: {len(fx)} fixings to {fx.index[-1].date()}")
    log = update_all(PriceStore(cfg.data_dir), symbols, cfg.download_start, progress=progress)
    log.to_csv(cfg.data_dir / "update_log.csv", index=False)
    good = log["status"].isin(["full", "appended", "unchanged"])
    progress("update: " + ", ".join(f"{n} {s}" for s, n in log["status"].value_counts().items()))
    bad_bench = set(cfg.benchmarks.values()) & set(log.loc[~good, "symbol"])
    if bad_bench or (~good).mean() > 0.05:
        raise RuntimeError(f"data update unhealthy: {(~good).sum()} of {len(log)} symbols failed {sorted(bad_bench)}")
    return log


def prepare(cfg: Config, panel: Panel | None = None) -> Run:
    panel = build_panel(cfg) if panel is None else panel
    schedule = quarterly_schedule(panel.calendar, cfg.start)
    selections, results = {}, {}
    for st in cfg.strategies:
        selections[st.name] = momentum_selections(panel, schedule, st.lookback_months, st.n, st.side)
        results[st.name] = run_backtest(panel.tr, schedule, selections[st.name], cfg.cost)
    start = schedule[0].exec_date
    benchmarks = {name: buy_and_hold(panel.bench[name], start) for name in panel.bench}
    universe = load_universe(cfg.universe_file)
    return Run(cfg, panel, schedule, selections, results, benchmarks, dict(zip(universe["ticker"], universe["name"])))


def _cagr(final: float, initial: float, years: float) -> float:
    return (final / initial) ** (1.0 / years) - 1.0


# ------------------------------------------------------------------------------- backtest


def step_backtest(run: Run, out: Path) -> pd.DataFrame:
    cfg, panel = run.cfg, run.panel
    stats = stats_table(run.navs, 100.0)
    stats["turnover_pa"] = pd.Series({k: r.turnover.sum() / run.years for k, r in run.results.items()})
    raw = panel.raw()
    stats["final_raw_yahoo"] = pd.Series(
        {
            st.name: run_backtest(
                raw.tr, run.schedule, momentum_selections(raw, run.schedule, st.lookback_months, st.n, st.side), cfg.cost
            ).nav.iloc[-1]
            for st in cfg.strategies
        }
    )
    stats.to_csv(out / "backtest_stats.csv", index_label="series")
    pd.DataFrame(run.navs).to_csv(out / "backtest_nav.csv", index_label="date", float_format="%.4f")
    pd.DataFrame(
        [
            {"strategy": name, "signal_date": r.signal_date.date(), "exec_date": r.exec_date.date(), "tickers": " ".join(sel)}
            for name, sels in run.selections.items()
            for r, sel in zip(run.schedule, sels)
        ]
    ).to_csv(out / "holdings_history.csv", index=False)

    first, last = run.schedule[0].exec_date.date(), panel.calendar[-1].date()
    subtitle = (
        "Winners / Losers N: the N stocks with the highest / lowest total return over the lookback, equally "
        "weighted. Rebalanced every quarter (signal: last trading day of the quarter, execution: next close; "
        f"grey lines), buy-and-hold in between, {cfg.cost_bps:g} bp costs on traded value. Total returns incl. "
        "dividends (rebuilt from Yahoo closes and dividends, corporate-action errors repaired), before taxes, "
        "in EUR. US prices converted at the Bundesbank USD/EUR reference rate. Universe = TODAY's index "
        "members for the whole history: stocks that left the index or went bankrupt are missing, so results "
        f"are too optimistic (especially the loser portfolios). {first} - {last}."
    )
    panels = {
        f"{lb}-month momentum": {st.name: run.results[st.name].nav for st in cfg.strategies if st.lookback_months == lb}
        for lb in cfg.lookbacks
    }
    styles = {st.name: (st.side, cfg.sizes.index(st.n)) for st in cfg.strategies}
    plots.plot_backtest(
        panels,
        styles,
        run.benchmarks,
        [r.exec_date for r in run.schedule],
        "BACKTEST (survivorship-biased) - simplistic momentum strategy, International (S&P 500 + DAX/MDAX/TecDAX)",
        subtitle,
        out / "backtest.png",
    )
    return stats


# ------------------------------------------------------------------------------- after tax


def step_aftertax(run: Run, out: Path) -> pd.DataFrame:
    """Lot-level accounts before and after tax, and their reconciliation to the fast engine."""
    cfg, panel = run.cfg, run.panel
    no_tax = TaxConfig()
    initial, years = cfg.initial_capital, run.years
    rows = {}

    def account_row(px, div, schedule, selection, tax, fast_final):
        pre = run_account(px, div, schedule, selection, cfg.cost, no_tax, initial)
        post = run_account(px, div, schedule, selection, cfg.cost, tax, initial)
        gain = pre.liquidation_value - initial
        return {
            "final_fast_engine": fast_final,
            "final_lot_engine": pre.nav.iloc[-1] / initial * 100.0,
            "reconciliation_gap": pre.nav.iloc[-1] / initial * 100.0 / fast_final - 1.0,
            "cagr_pretax": _cagr(pre.liquidation_value, initial, years),
            "cagr_aftertax_held": _cagr(post.nav.iloc[-1], initial, years),
            "cagr_aftertax": _cagr(post.liquidation_value, initial, years),
            "final_aftertax_eur": post.liquidation_value,
            "tax_paid_eur": float(post.tax_paid.sum()),
            "exit_tax_eur": post.exit_tax,
            "wealth_lost_to_tax": 1.0 - (post.liquidation_value - initial) / gain,
            "loss_pot_eur": post.loss_pot,
        }

    for st in cfg.strategies:
        rows[st.name] = account_row(
            panel.px, panel.div, run.schedule, run.selections[st.name], cfg.tax, run.results[st.name].nav.iloc[-1]
        )
    etf_tax = cfg.tax.for_fund()
    for name in panel.bench:
        fast_final = run.benchmarks[name].iloc[-1] * (1.0 - cfg.cost)  # the account pays the entry fee
        rows[name] = account_row(panel.bench_px, panel.bench_div, run.schedule[:1], [[name]], etf_tax, fast_final)
    table = pd.DataFrame(rows).T
    table["tax_drag"] = table["cagr_pretax"] - table["cagr_aftertax"]
    notes = TAX_NOTES.get(cfg.tax.regime, ("custom tax settings, see config", "same settings as a fund"))
    strategy_note = notes[0].format(threshold=cfg.tax.threshold, rate=cfg.tax.rate, allowance=cfg.tax.allowance)
    fund_note = notes[1]
    table.to_csv(out / "aftertax_stats.csv", index_label="series")
    plots.plot_aftertax(
        table,
        out / "aftertax.png",
        "After tax: what is left once every rebalance is a taxable event",
        f"EUR {initial:,.0f} invested {run.schedule[0].exec_date.date()}, CAGR to {panel.calendar[-1].date()} after "
        f"selling everything. Strategies: {strategy_note}. Benchmarks: {fund_note}.",
    )
    return table


# ------------------------------------------------------------------------------- robustness


def step_robustness(run: Run, out: Path, progress=print) -> dict[str, pd.DataFrame]:
    cfg, panel, schedule = run.cfg, run.panel, run.schedule
    ew = run_backtest(panel.tr, schedule, universe_selections(panel, schedule, max(cfg.lookbacks)), cfg.cost)
    ew_stats = perf_stats(ew.nav, 100.0)
    bench_cagr = {name: perf_stats(nav, 100.0)["cagr"] for name, nav in run.benchmarks.items()}

    progress(f"random portfolios: {cfg.n_random} per configuration")
    rows, cells = [], []
    for lb in cfg.lookbacks:
        for n in cfg.sizes:
            sample = random_portfolios(panel, schedule, lb, n, cfg.n_random, cfg.cost, cfg.seed).stats()
            marks = {EW_NAME: (ew_stats["cagr"], plots.INK)}
            marks.update({name: (value, plots.NEUTRAL) for name, value in bench_cagr.items()})
            for side in cfg.sides:
                st = Strategy(side, n, lb)
                ps = perf_stats(run.results[st.name].nav, 100.0)
                marks[st.name] = (ps["cagr"], plots.SIDE_COLOR[side])
                rows.append(
                    {
                        "strategy": st.name,
                        "cagr": ps["cagr"],
                        "random_p05": sample["cagr"].quantile(0.05),
                        "random_median": sample["cagr"].median(),
                        "random_p95": sample["cagr"].quantile(0.95),
                        "cagr_percentile": percentile_of(ps["cagr"], sample["cagr"]),
                        "sharpe": ps["sharpe"],
                        "random_median_sharpe": sample["sharpe"].median(),
                        "sharpe_percentile": percentile_of(ps["sharpe"], sample["sharpe"]),
                        "max_dd": ps["max_dd"],
                        "random_median_max_dd": sample["max_dd"].median(),
                    }
                )
            cells.append({"heading": f"{n} random names, {lb}-month eligibility", "sample": sample["cagr"].to_numpy(), "marks": marks})
    random_table = pd.DataFrame(rows).set_index("strategy")
    random_table.to_csv(out / "random_portfolios.csv")
    plots.plot_random(
        cells,
        out / "random_portfolios.png",
        "Random portfolios: how much of the result is the universe, not the ranking?",
        f"Distribution of CAGR over {cfg.n_random:,} portfolios that draw their names at random from the same "
        "eligible universe on the same quarterly schedule with the same costs. A strategy adds something only "
        "to the extent it sits in the tail of this distribution. The universe itself is survivorship-biased, "
        "which is why even the random portfolios beat the indices.",
    )

    progress(f"bootstrap: {cfg.n_bootstrap} resamples, mean block {cfg.block_days} sessions")
    names = [st.name for st in cfg.strategies]
    frame = pd.DataFrame({**{k: run.results[k].nav for k in names}, EW_NAME: ew.nav, **run.benchmarks}).dropna()
    pairs = [
        (Strategy("winners", n, lb).name, Strategy("losers", n, lb).name)
        for lb in cfg.lookbacks
        for n in cfg.sizes
        if {"winners", "losers"} <= set(cfg.sides)
    ] + [(name, EW_NAME) for name in names]
    ci, diffs = bootstrap(frame, pairs, cfg.n_bootstrap, cfg.block_days, cfg.seed)
    ci.to_csv(out / "bootstrap_ci.csv", index=False)
    diffs.to_csv(out / "bootstrap_pairs.csv", index=False)
    colors = {st.name: plots.SIDE_COLOR[st.side] for st in cfg.strategies}
    colors.update({EW_NAME: plots.INK, **{b: plots.NEUTRAL for b in run.benchmarks}})
    plots.plot_intervals(
        ci,
        colors,
        out / "bootstrap_ci.png",
        "Bootstrap confidence intervals (95%)",
        f"Stationary block bootstrap of daily returns: {cfg.n_bootstrap:,} resamples, mean block {cfg.block_days} "
        "sessions, all series resampled with the same blocks. The interval describes sampling noise in this one "
        "history; it cannot see survivorship bias, which shifts every strategy the same way.",
    )

    progress("deflated Sharpe ratio: trial grid")
    trials = {}
    for lb in sorted(set(cfg.trial_lookbacks) | set(cfg.lookbacks)):
        for n in sorted(set(cfg.trial_sizes) | set(cfg.sizes)):
            for side in cfg.sides:
                st = Strategy(side, n, lb)
                if st.name in run.results:
                    nav = run.results[st.name].nav
                else:
                    nav = run_backtest(panel.tr, schedule, momentum_selections(panel, schedule, lb, n, side), cfg.cost).nav
                trials[st.name] = monthly_returns(nav)
    trial_returns = pd.DataFrame(trials)
    absolute = deflated_sharpe_table(trial_returns, names, 12.0).set_index("series")
    active = deflated_sharpe_table(trial_returns.sub(monthly_returns(ew.nav), axis=0), names, 12.0).set_index("series")
    dsr = absolute.join(active.add_prefix("active_"))
    dsr.to_csv(out / "deflated_sharpe.csv")
    trial_table = pd.DataFrame(
        {
            "sharpe_ann": trial_returns.mean() / trial_returns.std(ddof=1) * np.sqrt(12.0),
            "cagr": (1.0 + trial_returns).prod() ** (12.0 / len(trial_returns)) - 1.0,
        }
    )
    trial_table.to_csv(out / "trial_grid.csv", index_label="trial")
    return {"random": random_table, "bootstrap_ci": ci, "bootstrap_pairs": diffs, "dsr": dsr, "trials": trial_table,
            "ew": pd.Series(ew_stats, name=EW_NAME)}


# ------------------------------------------------------------------------------- live


def step_live(run: Run, out: Path, today: pd.Timestamp | None = None) -> dict:
    cfg, panel = run.cfg, run.panel
    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    status = signal_status(panel.calendar[-1], today)
    status["last_signal_date"] = run.schedule[-1].signal_date.date().isoformat()
    status["last_exec_date"] = run.schedule[-1].exec_date.date().isoformat()
    holdings = pd.concat(
        [current_holdings(panel, st.name, run.schedule, run.selections[st.name], run.labels) for st in cfg.strategies],
        ignore_index=True,
    )
    preview = pd.concat(
        [rebalance_preview(panel, st, run.selections[st.name][-1], run.labels) for st in cfg.strategies],
        ignore_index=True,
    )
    _, restated = sync_ledger(
        cfg.data_dir / "live" / "ledger.json",
        {name: (run.schedule, sel) for name, sel in run.selections.items()},
        today,
    )
    holdings.to_csv(out / "live_holdings.csv", index=False)
    preview.to_csv(out / "live_preview.csv", index=False)
    restated.to_csv(out / "ledger_restatements.csv", index=False)
    return {"status": status, "holdings": holdings, "preview": preview, "restated": restated}


# ------------------------------------------------------------------------------- data quality


def step_quality(run: Run, out: Path) -> dict:
    cfg, panel = run.cfg, run.panel
    recent = panel.bars.iloc[-cfg.max_stale_sessions :].any()
    stale = sorted(recent.index[~recent])
    first_bar = panel.bars.idxmax()
    if len(panel.flags):
        panel.flags.to_csv(out / "data_repairs.csv", index=False)
    log_path = cfg.data_dir / "update_log.csv"
    statuses = pd.read_csv(log_path)["status"].value_counts().to_dict() if log_path.exists() else {}
    return {
        "as_of": panel.calendar[-1].date().isoformat(),
        "names": panel.tr.shape[1],
        "missing": panel.missing,
        "stale": stale,
        "listed_after_start": int((first_bar > pd.Timestamp(cfg.start)).sum()),
        "eligible_first": int(panel.eligible(run.schedule[0].signal_date, max(cfg.lookbacks)).sum()),
        "eligible_last": int(panel.eligible(run.schedule[-1].signal_date, max(cfg.lookbacks)).sum()),
        "repairs": panel.flags,
        "update_statuses": statuses,
    }


# ------------------------------------------------------------------------------- report


def _pct(v) -> str:
    return "" if pd.isna(v) else f"{v:.1%}"


def _num(v) -> str:
    return "" if pd.isna(v) else f"{v:,.0f}"


def _dec(v) -> str:
    return "" if pd.isna(v) else f"{v:.2f}"


def md_table(df: pd.DataFrame, formats: dict, index_label: str | None = None) -> str:
    """Markdown table of the columns named in `formats`, each through its formatter."""
    cols = list(formats)
    head = ([index_label] if index_label else []) + cols
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    for key, row in df.iterrows():
        cells = ([str(key)] if index_label else []) + [formats[c](row[c]) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(run: Run, out: Path, backtest=None, aftertax=None, robust=None, live=None, quality=None) -> Path:
    cfg = run.cfg
    parts = [f"# Momentum Lab report - data as of {run.panel.calendar[-1].date()}", ""]
    if quality:
        parts += [
            f"Universe: {quality['names']} names with data ({quality['eligible_first']} rankable at the first "
            f"rebalance, {quality['eligible_last']} at the latest). {quality['listed_after_start']} of them listed "
            f"after {cfg.start}. Stale (no bar in {cfg.max_stale_sessions} sessions): "
            f"{', '.join(quality['stale']) or 'none'}. No data: {', '.join(quality['missing']) or 'none'}.",
            "",
        ]
    if backtest is not None:
        view = backtest.rename(
            columns={"final": "Final (100)", "cagr": "CAGR", "vol": "Vol", "sharpe": "Sharpe", "max_dd": "Max DD",
                     "turnover_pa": "Turnover p.a.", "final_raw_yahoo": "Final, raw Yahoo"}
        )
        parts += [
            "## Backtest (before tax, survivorship-biased)",
            "",
            "![backtest](backtest.png)",
            "",
            md_table(view, {"Final (100)": _num, "CAGR": _pct, "Vol": _pct, "Sharpe": _dec, "Max DD": _pct,
                            "Turnover p.a.": _pct, "Final, raw Yahoo": _num}, "Series"),
            "",
            "`Final, raw Yahoo` is the same strategy on Yahoo's adjusted close as delivered, without the "
            "corporate-action repairs and the traded-history filter.",
            "",
        ]
    if aftertax is not None:
        view = aftertax.rename(
            columns={"cagr_pretax": "CAGR before tax", "cagr_aftertax": "CAGR after tax", "tax_drag": "Tax drag",
                     "wealth_lost_to_tax": "Gain lost to tax", "final_aftertax_eur": "Final EUR after tax",
                     "loss_pot_eur": "Loss pot EUR", "reconciliation_gap": "Engine gap"}
        )
        parts += [
            "## After tax",
            "",
            "![after tax](aftertax.png)",
            "",
            md_table(view, {"CAGR before tax": _pct, "CAGR after tax": _pct, "Tax drag": _pct,
                            "Gain lost to tax": _pct, "Final EUR after tax": _num, "Loss pot EUR": _num,
                            "Engine gap": lambda v: f"{v:+.2%}"}, "Series"),
            "",
            f"EUR {cfg.initial_capital:,.0f} start, everything sold on the last day. `Engine gap` is the lot-level "
            "account before tax against the fast total-return engine: two independent implementations of the "
            "same portfolio. `Gain lost to tax` compares final gains, so it includes the growth the tax payments "
            "would have compounded into.",
            "",
        ]
    if robust is not None:
        rnd = robust["random"].rename(
            columns={"cagr": "CAGR", "random_p05": "Random 5%", "random_median": "Random median",
                     "random_p95": "Random 95%", "cagr_percentile": "CAGR percentile",
                     "sharpe_percentile": "Sharpe percentile"}
        )
        pairs = robust["bootstrap_pairs"]
        pairs = pairs.assign(pair=pairs["a"] + " minus " + pairs["b"]).set_index("pair")
        cagr_pairs = pairs[pairs["stat"] == "cagr"].rename(
            columns={"estimate": "CAGR difference", "lo": "95% low", "hi": "95% high", "p_a_beats_b": "P(diff > 0)"}
        )
        dsr = robust["dsr"].rename(
            columns={"sharpe_ann": "Sharpe (monthly, ann.)", "psr_vs_zero": "PSR vs 0", "dsr": "DSR",
                     "active_sharpe_ann": "Active Sharpe", "active_dsr": "Active DSR",
                     "active_psr_vs_zero": "Active PSR vs 0"}
        )
        first = robust["dsr"].iloc[0]
        parts += [
            "## Robustness",
            "",
            "### Random portfolios",
            "",
            "![random portfolios](random_portfolios.png)",
            "",
            md_table(rnd, {"CAGR": _pct, "Random 5%": _pct, "Random median": _pct, "Random 95%": _pct,
                           "CAGR percentile": _pct, "Sharpe percentile": _pct}, "Strategy"),
            "",
            f"Equal-weight universe, same schedule and costs: CAGR {_pct(robust['ew']['cagr'])}, "
            f"Sharpe {_dec(robust['ew']['sharpe'])}, max drawdown {_pct(robust['ew']['max_dd'])}.",
            "",
            "### Bootstrap",
            "",
            "![bootstrap](bootstrap_ci.png)",
            "",
            md_table(cagr_pairs, {"CAGR difference": _pct, "95% low": _pct, "95% high": _pct, "P(diff > 0)": _pct}, "Pair"),
            "",
            "### Deflated Sharpe ratio",
            "",
            md_table(dsr, {"Sharpe (monthly, ann.)": _dec, "PSR vs 0": _pct, "DSR": _pct, "Active Sharpe": _dec,
                           "Active PSR vs 0": _pct, "Active DSR": _pct}, "Strategy"),
            "",
            f"Trials: {int(first['n_trials'])} variants (lookbacks {list(cfg.trial_lookbacks)} months x sizes "
            f"{list(cfg.trial_sizes)} x {list(cfg.sides)}), about {first['n_effective']:.1f} effective after "
            f"correlation. Expected best Sharpe among that many skill-less trials: "
            f"{first['expected_max_sharpe_ann']:.2f} absolute, {first['active_expected_max_sharpe_ann']:.2f} "
            "active. `Active` is the return over the equal-weight universe, which removes most of the "
            "survivorship lift the absolute numbers carry.",
            "",
        ]
    if live is not None:
        s = live["status"]
        final = "final - trade at the next close" if s["signal_is_final"] else f"{s['weekdays_to_signal']} weekdays away"
        parts += [
            "## Live",
            "",
            f"Last rebalance: signal {s['last_signal_date']}, executed {s['last_exec_date']}. Next signal "
            f"{s['next_signal_date']} ({final}).",
            "",
        ]
        summary = live["holdings"].groupby("strategy", sort=False).agg(
            holdings=("ticker", " ".join), since_rebalance=("return_since_rebalance", "mean")
        )
        trades = live["preview"][live["preview"]["action"] != "HOLD"].groupby(["strategy", "action"], sort=False)["ticker"].agg(" ".join).unstack()
        summary = summary.join(trades).fillna("")
        cols = {"holdings": str, "since_rebalance": _pct}
        cols.update({c: str for c in ("BUY", "SELL") if c in summary})
        parts += [md_table(summary, cols, "Strategy"), "",
                  "`since_rebalance` is the equal-weight return of the current holdings since the last rebalance. "
                  "BUY / SELL is the trade list if the signal were taken at the latest close.", ""]
        if len(live["restated"]):
            parts += [f"**{len(live['restated'])} past rebalances no longer recompute to the frozen ledger** "
                      "(see ledger_restatements.csv): the data behind them was revised.", ""]
        else:
            parts += ["Ledger check: every recomputed past rebalance matches the frozen decisions.", ""]
    if quality and len(quality["repairs"]):
        rep = quality["repairs"].copy()
        rep["date"] = rep["date"].dt.date.astype(str)
        rep = rep.set_index("ticker")
        parts += [
            "## Data repairs",
            "",
            md_table(rep, {"date": str, "rule": str, "reported": _dec, "used": _dec,
                           "yahoo_adj_return": _pct, "day_return_used": _pct}, "Ticker"),
            "",
            "`yahoo_adj_return` is the one-day return implied by Yahoo's adjusted close; `day_return_used` is "
            "what the rebuilt series shows.",
            "",
        ]
    path = out / "report.md"
    path.write_text("\n".join(parts))
    return path
