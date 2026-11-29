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


DKK_PER_EUR = 7.46038  # ERM II central rate; the krone is pegged to the euro within a narrow band


@dataclass(frozen=True)
class TaxConfig:
    """How an account is taxed, in the account currency (EUR).

    The bare defaults are a plain flat tax withheld at each sale. `TaxConfig.denmark()` and
    `TaxConfig.germany()` are the two real regimes, each applying today's rules to the whole
    history as a what-if.
    """

    rate: float = 0.0  # on yearly taxable income up to `threshold`
    allowance: float = 0.0  # yearly tax-free amount
    rate_high: float | None = None  # above `threshold`; None for a flat tax
    threshold: float = float("inf")
    losses_offset_dividends: bool = False  # else share losses only offset share gains
    basis: str = "fifo"  # cost basis of a partial sale: "fifo" or "average"
    settle: str = "event"  # "event": withheld at each sale and dividend; "annual": paid at the turn of the year
    mark_to_market: bool = False  # taxed every year on unrealised gains as well
    regime: str = "custom"

    def __post_init__(self) -> None:
        if self.basis not in ("fifo", "average") or self.settle not in ("event", "annual"):
            raise ValueError(f"unknown basis/settle: {self.basis!r}, {self.settle!r}")

    @classmethod
    def denmark(cls, threshold_dkk: float = 79_400.0) -> "TaxConfig":
        """Share income (aktieindkomst) of a private investor, 2026 rates: 27% up to the
        progression threshold and 42% above it (double the threshold for a married couple).
        Gains use the average purchase price; losses on listed shares offset gains and
        dividends on listed shares and carry forward; nothing is withheld on gains, the
        year's tax is paid at the turn of the year."""
        return cls(
            rate=0.27,
            rate_high=0.42,
            threshold=threshold_dkk / DKK_PER_EUR,
            losses_offset_dividends=True,
            basis="average",
            settle="annual",
            regime="dk",
        )

    @classmethod
    def germany(cls, allowance: float = 1000.0) -> "TaxConfig":
        """Abgeltungsteuer 25% plus 5.5% solidarity surcharge, withheld by the custodian at
        each event, Sparer-Pauschbetrag, FIFO, share losses only against share gains."""
        return cls(rate=0.26375, allowance=allowance, regime="de")

    def for_fund(self) -> "TaxConfig":
        """The same investor holding an equity index fund instead of single shares."""
        if self.regime == "dk":  # equity ETF on the tax agency's list: yearly mark-to-market
            return replace(self, mark_to_market=True)
        if self.regime == "de":  # 30% partial exemption (Teilfreistellung) for equity funds
            return replace(self, rate=self.rate * 0.7)
        return self


TAX_REGIMES = {"dk": TaxConfig.denmark, "de": TaxConfig.germany}


@dataclass(frozen=True)
class Config:
    start: str = "2004-04-01"  # first execution date; its signal is the prior quarter-end
    download_start: str = "2003-01-01"  # needs the longest lookback before `start`
    cost_bps: float = 10.0  # charged on traded value, each side
    initial_capital: float = 100_000.0  # EUR; only matters after tax (brackets and allowances are fixed amounts)
    lookbacks: tuple[int, ...] = (6, 3)
    sizes: tuple[int, ...] = (10, 20)
    sides: tuple[str, ...] = ("winners", "losers")
    benchmarks: dict[str, str] = field(
        default_factory=lambda: {"S&P 500 (SPY, EUR)": "SPY", "DAX": "^GDAXI"}
    )
    max_stale_sessions: int = 5  # a price older than this is not tradable for selection
    tax: TaxConfig = field(default_factory=TaxConfig.denmark)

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
            if key == "tax":  # `regime` picks a preset; the other keys adjust it
                spec = dict(value)
                regime = spec.pop("regime", None)
                base = TAX_REGIMES[regime]() if regime else cfg.tax
                if "threshold_dkk" in spec:
                    spec["threshold"] = spec.pop("threshold_dkk") / DKK_PER_EUR
                value = replace(base, **spec)
            elif key.endswith(("_dir", "_file")):
                value = Path(value)
            elif isinstance(value, list):
                value = tuple(value)
            updates[key] = value
        return replace(cfg, **updates)
