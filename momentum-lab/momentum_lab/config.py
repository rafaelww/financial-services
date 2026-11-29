"""Run configuration. The defaults reproduce the reference setup; a TOML file can override them."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Strategy:
    side: str  # "winners" or "losers"
    n: int
    lookback_months: int
    prefix: str = "Intl"

    @property
    def name(self) -> str:
        return f"{self.prefix} {self.side.capitalize()} {self.n} ({self.lookback_months}M)"


@dataclass(frozen=True)
class TaxConfig:
    """German private-investor regime, applied to the whole history as a what-if."""

    rate: float = 0.26375  # 25% Abgeltungsteuer + 5.5% solidarity surcharge on it
    allowance: float = 1000.0  # Sparer-Pauschbetrag per calendar year, single filer


@dataclass(frozen=True)
class Config:
    start: str = "2004-04-01"  # first execution date; its signal is the prior quarter-end
    download_start: str = "2003-01-01"  # needs the longest lookback before `start`
    cost_bps: float = 10.0  # charged on traded value, each side
    initial_capital: float = 100_000.0  # EUR; only matters after tax (the allowance is a fixed amount)
    lookbacks: tuple[int, ...] = (6, 3)
    sizes: tuple[int, ...] = (10, 20)
    sides: tuple[str, ...] = ("winners", "losers")
    benchmarks: dict[str, str] = field(
        default_factory=lambda: {"S&P 500 (SPY, EUR)": "SPY", "DAX": "^GDAXI"}
    )
    max_stale_sessions: int = 5  # a price older than this is not tradable for selection
    tax: TaxConfig = TaxConfig()

    # robustness suite
    n_random: int = 1000
    n_bootstrap: int = 2000
    block_days: int = 21  # mean block length of the stationary bootstrap
    seed: int = 7
    trial_lookbacks: tuple[int, ...] = (1, 3, 6, 9, 12)
    trial_sizes: tuple[int, ...] = (5, 10, 20, 30, 50)

    data_dir: Path = ROOT / "data"
    output_dir: Path = ROOT / "output"
    universe_file: Path = ROOT / "universe" / "constituents.csv"

    @property
    def cost(self) -> float:
        return self.cost_bps / 1e4

    @property
    def strategies(self) -> list[Strategy]:
        return [Strategy(s, n, lb) for lb in self.lookbacks for s in self.sides for n in self.sizes]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if path is None:
            default = ROOT / "config.toml"
            if not default.exists():
                return cfg
            path = default
        raw = tomllib.loads(Path(path).read_text())
        known = {f.name: f for f in fields(cls)}
        updates = {}
        for key, value in raw.items():
            if key not in known:
                raise KeyError(f"unknown config key: {key}")
            if key == "tax":
                value = replace(cfg.tax, **value)
            elif key.endswith(("_dir", "_file")):
                value = Path(value)
            elif isinstance(value, list):
                value = tuple(value)
            updates[key] = value
        return replace(cfg, **updates)
