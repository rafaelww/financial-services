"""Command line: python -m momentum_lab <command>."""
from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from . import pipeline
from .config import Config
from .universe import load_universe, save_universe, scrape_universe

COMMANDS = {
    "universe": "re-scrape today's index members into universe/constituents.csv",
    "update": "download new sessions for every symbol and the FX rate",
    "backtest": "run the strategies, write statistics and the equity chart",
    "aftertax": "lot-level accounts after tax (Danish rules by default), reconciled to the backtest",
    "robustness": "random portfolios, bootstrap intervals, deflated Sharpe ratio",
    "live": "current holdings, next trade list, ledger check",
    "nightly": "update, then every step, then report.md",
}


def _show(df: pd.DataFrame, percent: tuple[str, ...] = ()) -> None:
    view = df.copy()
    for col in view.columns:
        if col in percent:
            view[col] = view[col].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
        elif pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda v: "" if pd.isna(v) else f"{v:,.2f}")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(view.to_string())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="momentum_lab", description=__doc__)
    parser.add_argument("command", choices=COMMANDS, help="; ".join(f"{k}: {v}" for k, v in COMMANDS.items()))
    parser.add_argument("--config", help="TOML file overriding the defaults (default: ./config.toml if present)")
    parser.add_argument("--skip-update", action="store_true", help="nightly: reuse the cached data")
    parser.add_argument("--skip-robustness", action="store_true", help="nightly: leave out the slow suite")
    args = parser.parse_args(argv)
    cfg = Config.load(args.config)
    started = time.time()

    if args.command == "universe":
        fresh = scrape_universe()
        old = set(load_universe(cfg.universe_file)["ticker"]) if cfg.universe_file.exists() else set()
        save_universe(fresh, cfg.universe_file)
        new = set(fresh["ticker"])
        print(f"{len(fresh)} names written to {cfg.universe_file}")
        print(f"added: {sorted(new - old) or 'none'}\nremoved: {sorted(old - new) or 'none'}")
        return 0
    if args.command == "update":
        pipeline.step_update(cfg)
        return 0

    if args.command == "nightly" and not args.skip_update:
        pipeline.step_update(cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    run = pipeline.prepare(cfg)
    out = cfg.output_dir
    print(f"panel: {run.panel.tr.shape[1]} names, {len(run.schedule)} rebalances, data to {run.panel.calendar[-1].date()}")
    done: dict = {}
    if args.command in ("backtest", "nightly"):
        done["backtest"] = pipeline.step_backtest(run, out)
        _show(done["backtest"][["final", "cagr", "vol", "sharpe", "max_dd", "turnover_pa"]],
              ("cagr", "vol", "max_dd", "turnover_pa"))
    if args.command in ("aftertax", "nightly"):
        done["aftertax"] = pipeline.step_aftertax(run, out)
        _show(done["aftertax"][["cagr_pretax", "cagr_aftertax", "tax_drag", "wealth_lost_to_tax", "reconciliation_gap"]],
              ("cagr_pretax", "cagr_aftertax", "tax_drag", "wealth_lost_to_tax", "reconciliation_gap"))
    if args.command == "robustness" or (args.command == "nightly" and not args.skip_robustness):
        done["robust"] = pipeline.step_robustness(run, out)
        _show(done["robust"]["random"][["cagr", "random_median", "cagr_percentile", "sharpe_percentile"]],
              ("cagr", "random_median", "cagr_percentile", "sharpe_percentile"))
        _show(done["robust"]["dsr"][["sharpe_ann", "dsr", "active_sharpe_ann", "active_dsr"]], ("dsr", "active_dsr"))
    if args.command in ("live", "nightly"):
        done["live"] = pipeline.step_live(run, out)
        print(", ".join(f"{k}={v}" for k, v in done["live"]["status"].items()))
        trades = done["live"]["preview"].groupby(["strategy", "action"], sort=False).size().unstack(fill_value=0)
        print("trade list if the signal were taken at the latest close (names per action):")
        _show(trades)
        if len(done["live"]["restated"]):
            print(f"WARNING: {len(done['live']['restated'])} past rebalances no longer match the frozen ledger")
    if args.command == "nightly":
        done["quality"] = pipeline.step_quality(run, out)
        print(f"report: {pipeline.write_report(run, out, **done)}")
    print(f"done in {time.time() - started:.0f}s, outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
