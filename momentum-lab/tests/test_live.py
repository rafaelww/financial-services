import json

import numpy as np
import pandas as pd

from momentum_lab.backtest import momentum_selections, quarterly_schedule
from momentum_lab.config import Config, Strategy
from momentum_lab.live import current_holdings, next_signal_date, rebalance_preview, signal_status, sync_ledger
from momentum_lab.panel import Panel


def test_next_signal_date_is_the_last_weekday_of_the_quarter():
    assert next_signal_date(pd.Timestamp("2026-11-27")) == pd.Timestamp("2026-12-31")
    assert next_signal_date(pd.Timestamp("2026-12-31")) == pd.Timestamp("2026-12-31")
    assert next_signal_date(pd.Timestamp("2024-03-28")) == pd.Timestamp("2024-03-29")


def test_signal_turns_final_when_the_quarter_ends_on_a_market_holiday():
    # Q1 2024 ended on Good Friday: the last session was Thursday 28 March.
    thursday = pd.Timestamp("2024-03-28")
    assert not signal_status(thursday, today=thursday)["signal_is_final"]
    assert signal_status(thursday, today=pd.Timestamp("2024-03-30"))["signal_is_final"]
    status = signal_status(pd.Timestamp("2026-11-27"), today=pd.Timestamp("2026-11-29"))
    assert status["weekdays_to_signal"] == 24 and not status["signal_is_final"]
    assert signal_status(pd.Timestamp("2026-12-31"), today=pd.Timestamp("2026-12-31"))["signal_is_final"]


def momentum_panel():
    cal = pd.bdate_range("2019-06-03", "2020-11-30")
    drift = {"UP": 0.002, "FLAT": 0.0, "DOWN": -0.002, "MID": 0.0005}
    tr = pd.DataFrame({k: 100.0 * np.exp(v * np.arange(len(cal))) for k, v in drift.items()}, index=cal)
    return Panel.from_prices(tr)


def test_holdings_and_preview_describe_the_current_cycle():
    panel = momentum_panel()
    strategy = Strategy("winners", 2, 3)
    schedule = quarterly_schedule(panel.calendar, "2019-10-01")
    selections = momentum_selections(panel, schedule, 3, 2, "winners")
    assert selections[-1] == ["UP", "MID"]
    held = current_holdings(panel, strategy.name, schedule, selections, {"UP": "Up Corp"})
    assert held["ticker"].tolist() == ["UP", "MID"]  # sorted by drifted weight
    assert held["weight"].sum() == 1.0 and held["weight"].iloc[0] > 0.5
    assert held["held_since"].tolist() == ["2019-10-01", "2019-10-01"]
    assert held["name"].tolist() == ["Up Corp", ""]

    preview = rebalance_preview(panel, strategy, ["UP", "DOWN"], {})
    assert preview.set_index("ticker")["action"].to_dict() == {"MID": "BUY", "DOWN": "SELL", "UP": "HOLD"}
    assert preview.set_index("ticker")["rank"].to_dict() == {"UP": 1, "MID": 2, "DOWN": 4}


def test_ledger_freezes_decisions_and_reports_restatements(tmp_path):
    path = tmp_path / "live" / "ledger.json"
    panel = momentum_panel()
    schedule = quarterly_schedule(panel.calendar, "2019-10-01")
    selections = momentum_selections(panel, schedule, 3, 2, "winners")
    day = pd.Timestamp("2020-11-30")

    _, restated = sync_ledger(path, {"W": (schedule[:-1], selections[:-1])}, day)
    assert restated.empty
    entries = json.loads(path.read_text())["strategies"]["W"]
    assert len(entries) == len(schedule) - 1 and {e["source"] for e in entries} == {"backfill"}

    # Next night: one new rebalance arrives, and a data revision changes an old one.
    revised = [list(s) for s in selections]
    revised[1] = ["UP", "FLAT"]
    _, restated = sync_ledger(path, {"W": (schedule, revised)}, day + pd.Timedelta(days=1))
    entries = json.loads(path.read_text())["strategies"]["W"]
    assert entries[-1]["source"] == "live" and entries[-1]["exec_date"] == schedule[-1].exec_date.date().isoformat()
    assert restated.to_dict("records") == [
        {"strategy": "W", "exec_date": schedule[1].exec_date.date().isoformat(), "frozen_only": "MID", "recomputed_only": "FLAT"}
    ]
    assert entries[1]["holdings"] == ["MID", "UP"]  # the frozen decision is kept


def test_config_defaults_and_toml_override(tmp_path):
    cfg = Config()
    assert [s.name for s in cfg.strategies][:2] == ["Intl Winners 10 (6M)", "Intl Winners 20 (6M)"]
    assert len(cfg.strategies) == 8 and cfg.cost == 0.001
    assert cfg.tax.regime == "dk" and (cfg.tax.rate, cfg.tax.rate_high) == (0.27, 0.42)
    toml = tmp_path / "c.toml"
    toml.write_text('cost_bps = 25\nsizes = [5]\ndata_dir = "/tmp/x"\n[tax]\nthreshold_dkk = 158800\n')
    custom = Config.load(toml)
    assert custom.cost == 0.0025 and custom.sizes == (5,) and str(custom.data_dir) == "/tmp/x"
    assert custom.tax.regime == "dk" and custom.tax.threshold == 2 * cfg.tax.threshold  # married couple
    toml.write_text('[tax]\nregime = "de"\nallowance = 2000\n')
    german = Config.load(toml).tax
    assert (german.rate, german.allowance, german.settle, german.basis) == (0.26375, 2000, "event", "fifo")
