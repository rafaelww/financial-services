"""Assemble cached bars into EUR panels and repair the corporate-action defects found in them.

Yahoo's adjusted close is not used for returns. It bakes in three kinds of error that turn
into fake one-day returns of tens of percent, exactly what a momentum ranking latches onto:

  R1  a cash/stock distribution on the day of a reverse split is quoted in pre-split shares,
      so it is too small by the split ratio            (EXPE 2011: -25% instead of +2%);
  R2  a spin-off is booked both as a split ratio and as a dividend, counting it twice
                                                       (DHR 2016: +61% instead of +4%);
  R3  a dividend amount that is simply wrong           (TPE.DE 2013: 1.00 on a 1.95 stock).

Total return is rebuilt from the split-adjusted close and the repaired distributions
(reinvested at the ex-date close). Every repair is listed in `Panel.flags`. The raw Yahoo
series is kept as `Panel.raw()` so the effect of the repairs can be measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .config import Config
from .data import PriceStore, load_fx
from .universe import load_universe

SPINOFF_MIN_YIELD = 0.05  # R2: a same-day forward "split" with a distribution above this
SUSPECT_YIELD = 0.08  # R3: distribution yield above this ...
SUSPECT_RETURN = 0.20  # ... with an ex-day total return beyond this is not credible
MIN_COVERAGE = 0.80  # share of calendar sessions in the lookback with a bar
MIN_TRADED = 0.90  # share of those bars with volume > 0


def clean_distributions(df: pd.DataFrame) -> tuple[pd.Series, list[dict]]:
    """Repair the per-share distributions of one symbol; returns them with a list of repairs."""
    prev = df["close"].shift(1)
    div = df["dividend"].astype(float).copy()
    flags: list[dict] = []

    def record(mask: pd.Series, rule: str, fixed: pd.Series) -> None:
        for day in df.index[mask.to_numpy()]:
            before = (df.at[day, "close"] + df.at[day, "dividend"]) / prev.at[day] - 1.0
            after = (df.at[day, "close"] + fixed.at[day]) / prev.at[day] - 1.0
            flags.append(
                {
                    "date": day,
                    "rule": rule,
                    "reported": float(df.at[day, "dividend"]),
                    "used": float(fixed.at[day]),
                    "day_return_reported": float(before),
                    "day_return_used": float(after),
                    "yahoo_adj_return": float(df["adjclose"].pct_change().at[day]),
                }
            )

    same_day = (div > 0) & (df["split"] != 1.0) & prev.notna()
    r1 = same_day & (df["split"] < 1.0)
    fixed = div.where(~r1, div / df["split"])
    r2 = same_day & (df["split"] > 1.0) & (fixed / prev > SPINOFF_MIN_YIELD)
    fixed = fixed.where(~r2, 0.0)
    day_return = (df["close"] + fixed) / prev - 1.0
    r3 = (fixed / prev > SUSPECT_YIELD) & (day_return.abs() > SUSPECT_RETURN)
    fixed = fixed.where(~r3, (prev - df["close"]).clip(lower=0.0))
    for mask, rule in ((r1 & ~r3, "R1 reverse split"), (r2, "R2 spin-off double count"), (r3, "R3 implausible amount")):
        record(mask, rule, fixed)
    return fixed, flags


def total_return_index(close: pd.Series, dividend: pd.Series) -> pd.Series:
    """Index that reinvests each distribution at the close of its ex-date; starts at 1."""
    ratio = (close + dividend) / close.shift(1)
    ratio.iloc[0] = 1.0
    return ratio.cumprod()


@dataclass
class Panel:
    tr: pd.DataFrame  # EUR total-return index per name, forward-filled from its first bar
    px: pd.DataFrame  # EUR split-adjusted close, forward-filled
    div: pd.DataFrame  # EUR distribution per share on its ex-date, else 0
    bars: pd.DataFrame  # the name has a bar that session
    traded: pd.DataFrame  # ... with volume > 0
    bench: pd.DataFrame  # EUR total-return benchmark indices
    fx: pd.Series  # USD per EUR on the calendar
    flags: pd.DataFrame  # corporate-action repairs
    bench_px: pd.DataFrame | None = None  # benchmark close and distributions, for the tax account
    bench_div: pd.DataFrame | None = None
    tr_raw: pd.DataFrame | None = None  # Yahoo adjusted close in EUR, untouched
    missing: list[str] = field(default_factory=list)
    max_stale: int = 5
    min_coverage: float = MIN_COVERAGE
    min_traded: float = MIN_TRADED
    label: str = "cleaned"

    def __post_init__(self) -> None:
        zero = np.zeros((1, self.tr.shape[1]), dtype=np.int32)
        self._cbars = np.vstack([zero, self.bars.to_numpy(dtype=np.int32).cumsum(axis=0)])
        self._ctraded = np.vstack([zero, self.traded.to_numpy(dtype=np.int32).cumsum(axis=0)])

    @property
    def calendar(self) -> pd.DatetimeIndex:
        return self.tr.index

    def _count(self, cum: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """Number of flagged sessions with position in (lo, hi]."""
        return cum[hi + 1] - cum[max(lo, -1) + 1]

    def eligible(self, signal_date: pd.Timestamp, months: int) -> pd.Series:
        """Names that could be ranked on `signal_date` with this lookback.

        A name needs a real price at both ends and must actually have traded through the
        lookback; a forward-filled or zero-volume history yields no momentum signal.
        """
        cal = self.calendar
        s = cal.get_loc(signal_date)
        a = cal.searchsorted(signal_date - pd.DateOffset(months=months), side="right") - 1
        if a < 0:
            return pd.Series(False, index=self.tr.columns)
        bars = self._count(self._cbars, a, s)
        traded = self._count(self._ctraded, a, s)
        ok = (
            (bars >= self.min_coverage * (s - a))
            & (traded >= self.min_traded * bars)
            & (self._count(self._ctraded, s - self.max_stale, s) > 0)
            & (self._count(self._ctraded, a - self.max_stale, a) > 0)
            & self.tr.iloc[s].notna().to_numpy()
            & self.tr.iloc[a].notna().to_numpy()
        )
        return pd.Series(ok, index=self.tr.columns)

    def raw(self) -> "Panel":
        """The naive view: Yahoo's adjusted close as delivered, any quoted name is eligible."""
        if self.tr_raw is None:
            raise ValueError("panel was built without raw adjusted closes")
        return replace(
            self, tr=self.tr_raw, traded=self.bars, min_coverage=0.0, min_traded=0.0, label="raw Yahoo"
        )

    @classmethod
    def from_prices(cls, tr: pd.DataFrame, px: pd.DataFrame | None = None, div: pd.DataFrame | None = None) -> "Panel":
        """Minimal panel around given price frames (tests, what-if runs)."""
        has = tr.notna()
        return cls(
            tr=tr,
            px=tr if px is None else px,
            div=tr * 0.0 if div is None else div,
            bars=has,
            traded=has,
            bench=pd.DataFrame(index=tr.index),
            fx=pd.Series(1.0, index=tr.index),
            flags=pd.DataFrame(),
        )


def build_panel(cfg: Config, universe: pd.DataFrame | None = None) -> Panel:
    universe = load_universe(cfg.universe_file) if universe is None else universe
    store = PriceStore(cfg.data_dir)
    currency = dict(zip(universe["ticker"], universe["currency"]))
    bench_frames = {name: store.read(sym) for name, sym in cfg.benchmarks.items()}
    absent = [name for name, frame in bench_frames.items() if frame is None]
    if absent:
        raise FileNotFoundError(f"benchmark data missing for {absent} - run `python -m momentum_lab update`")

    calendar = pd.DatetimeIndex([])
    for frame in bench_frames.values():
        calendar = calendar.union(frame.index)
    calendar = calendar[calendar >= pd.Timestamp(cfg.download_start)]
    rates = load_fx(cfg.data_dir)
    fx = rates.reindex(calendar.union(rates.index)).ffill().reindex(calendar)

    tr, px, div, raw, bars, traded, flags, missing = {}, {}, {}, {}, {}, {}, [], []
    for sym in universe["ticker"]:
        frame = store.read(sym)
        if frame is None or frame.empty:
            missing.append(sym)
            continue
        frame = frame[frame.index.isin(calendar)]
        if len(frame) < 2:
            missing.append(sym)
            continue
        fixed, sym_flags = clean_distributions(frame)
        flags += [{"ticker": sym, **f} for f in sym_flags]
        rate = fx if currency[sym] == "USD" else 1.0
        tr[sym] = total_return_index(frame["close"], fixed).reindex(calendar).ffill() / rate
        px[sym] = frame["close"].reindex(calendar).ffill() / rate
        div[sym] = fixed.reindex(calendar).fillna(0.0) / rate
        raw[sym] = frame["adjclose"].reindex(calendar).ffill() / rate
        bars[sym] = frame["close"].reindex(calendar).notna()
        traded[sym] = (frame["volume"].fillna(0.0) > 0).reindex(calendar, fill_value=False)

    bench, bench_px, bench_div = {}, {}, {}
    for name, frame in bench_frames.items():
        frame = frame[frame.index.isin(calendar)]
        rate = fx if _is_usd(cfg.benchmarks[name]) else 1.0
        bench[name] = total_return_index(frame["close"], frame["dividend"]).reindex(calendar).ffill() / rate
        bench_px[name] = frame["close"].reindex(calendar).ffill() / rate
        bench_div[name] = frame["dividend"].reindex(calendar).fillna(0.0) / rate

    flag_frame = pd.DataFrame(flags)
    if len(flag_frame):
        flag_frame = flag_frame.sort_values(["date", "ticker"]).reset_index(drop=True)
    return Panel(
        tr=pd.DataFrame(tr),
        px=pd.DataFrame(px),
        div=pd.DataFrame(div),
        bars=pd.DataFrame(bars),
        traded=pd.DataFrame(traded),
        bench=pd.DataFrame(bench),
        fx=fx,
        flags=flag_frame,
        bench_px=pd.DataFrame(bench_px),
        bench_div=pd.DataFrame(bench_div),
        tr_raw=pd.DataFrame(raw),
        missing=missing,
        max_stale=cfg.max_stale_sessions,
    )


def _is_usd(symbol: str) -> bool:
    """Benchmarks quoted in USD: anything that is not an index (^...) or a suffixed foreign line."""
    return not symbol.startswith("^") and "." not in symbol
