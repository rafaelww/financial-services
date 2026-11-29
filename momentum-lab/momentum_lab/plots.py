"""Static charts (PNG). Colour carries the side (winners/losers), dash the portfolio size."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from .metrics import drawdown

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
RED = "#ec4647"
ORANGE = "#f47230"
NEUTRAL = "#8a8a8a"
SIDE_COLOR = {"winners": BLUE, "losers": RED}
DASHES = ["-", (0, (5, 2)), (0, (1.5, 1.5))]
BENCH_STYLE = [dict(color=INK, lw=1.6), dict(color=NEUTRAL, lw=1.4)]

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)


def _thousands(x: float, _pos=None) -> str:
    return f"{x:,.0f}"


def _spread(positions: np.ndarray, gap: float) -> np.ndarray:
    """Push label positions apart until neighbours are at least `gap` apart."""
    order = np.argsort(positions)
    y = positions[order].astype(float).copy()
    for _ in range(200):
        moved = False
        for i in range(len(y) - 1):
            short = gap - (y[i + 1] - y[i])
            if short > 1e-9:
                y[i] -= short / 2
                y[i + 1] += short / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(y)
    out[order] = y
    return out


def _end_labels(ax, series: dict[str, pd.Series], x_pad: pd.Timedelta) -> None:
    """Name and final value at the right end of each line, nudged apart with leaders."""
    names = list(series)
    last_x = max(s.index[-1] for s in series.values())
    finals = np.array([series[n].iloc[-1] for n in names])
    lo, hi = np.log10(ax.get_ylim())
    spaced = _spread(np.log10(finals), (hi - lo) * 0.034)
    for name, final, y in zip(names, finals, spaced):
        ax.annotate(
            f"{name}  {final:,.0f}",
            xy=(last_x, final),
            xytext=(last_x + x_pad, 10**y),
            va="center",
            fontsize=7.6,
            color=INK,
            arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6, shrinkA=0, shrinkB=1),
        )


def plot_backtest(
    panels: dict[str, dict[str, pd.Series]],
    styles: dict[str, tuple[str, int]],
    benchmarks: dict[str, pd.Series],
    rebalance_dates: list[pd.Timestamp],
    title: str,
    subtitle: str,
    path: Path,
) -> None:
    """One column per lookback: equity curves on a log scale above their drawdowns.

    `styles` maps a strategy name to (side, size rank) which pick its colour and dash.
    """
    ncol = len(panels)
    fig = plt.figure(figsize=(8.2 * ncol, 10.2))
    grid = fig.add_gridspec(2, ncol, height_ratios=[3.7, 1], hspace=0.05, wspace=0.16,
                            left=0.05, right=0.985, top=0.868, bottom=0.045)
    fig.text(0.05, 0.975, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.05, 0.948, "\n".join(textwrap.wrap(subtitle, 250)), fontsize=7.6, color=INK_2,
             va="top", linespacing=1.45)

    ymax = max(s.max() for group in panels.values() for s in group.values())
    ymin = min(min(s.min() for group in panels.values() for s in group.values()),
               min(b.min() for b in benchmarks.values()))
    for c, (heading, group) in enumerate(panels.items()):
        ax = fig.add_subplot(grid[0, c])
        dd = fig.add_subplot(grid[1, c], sharex=ax)
        for day in rebalance_dates:
            ax.axvline(day, color="#f0f0f0", lw=0.5, zorder=0)
        drawn: dict[str, pd.Series] = {}
        for name, nav in group.items():
            side, rank = styles[name]
            kw = dict(color=SIDE_COLOR[side], lw=1.35, ls=DASHES[rank % len(DASHES)])
            ax.plot(nav.index, nav.to_numpy(), label=name, **kw)
            dd.plot(nav.index, drawdown(nav).to_numpy(), **{**kw, "lw": 0.9})
            drawn[name] = nav
        for (name, nav), kw in zip(benchmarks.items(), BENCH_STYLE):
            ax.plot(nav.index, nav.to_numpy(), label=name, **kw)
            dd.plot(nav.index, drawdown(nav).to_numpy(), **{**kw, "lw": 0.9})
            drawn[name] = nav

        ax.set_yscale("log")
        ax.set_ylim(ymin * 0.85, ymax * 1.6)
        ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
        ax.grid(True, which="major", axis="y", color=GRID, lw=0.7)
        ax.set_title(heading, loc="left", fontsize=10, color=INK, pad=6)
        if c == 0:
            ax.set_ylabel("Value in EUR (start = 100, log scale)")
            dd.set_ylabel("Drawdown")
        first, last = next(iter(drawn.values())).index[[0, -1]]
        span = last - first
        ax.set_xlim(first - span * 0.01, last + span * 0.27)
        _end_labels(ax, drawn, span * 0.02)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.95, edgecolor=GRID,
                  handlelength=2.6, borderpad=0.7)
        ax.tick_params(labelbottom=False, length=0)

        dd.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        dd.set_ylim(-0.75, 0.02)
        dd.set_yticks([0, -0.2, -0.4, -0.6])
        dd.grid(True, axis="y", color=GRID, lw=0.7)
        dd.tick_params(length=0)
        ticks = range((first.year // 4 + 1) * 4, last.year + 1, 4)  # the label margin gets no ticks
        dd.set_xticks([pd.Timestamp(year=y, month=1, day=1) for y in ticks])
        dd.set_xticklabels([str(y) for y in ticks])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_random(cells: list[dict], path: Path, title: str, subtitle: str) -> None:
    """Small multiples: CAGR distribution of random portfolios with the strategies marked.

    Each cell: {"heading", "sample" (array of CAGRs), "marks" {label: (value, color)}}.
    """
    ncol = 2
    nrow = int(np.ceil(len(cells) / ncol))
    height = 3.6 * nrow + 1.5
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, height), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.98, top=1 - 1.45 / height, bottom=0.09, hspace=0.42, wspace=0.14)
    fig.text(0.06, 0.985, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.06, 0.985 - 0.33 / height, "\n".join(textwrap.wrap(subtitle, 185)),
             fontsize=8, color=INK_2, va="top", linespacing=1.45)
    lo = min(min(c["sample"].min(), *[v for v, _ in c["marks"].values()]) for c in cells)
    hi = max(max(c["sample"].max(), *[v for v, _ in c["marks"].values()]) for c in cells)
    pad = (hi - lo) * 0.04
    bins = np.linspace(lo - pad, hi + pad, 64)
    for ax, cell in zip(axes.ravel(), cells):
        counts, _, _ = ax.hist(cell["sample"], bins=bins, color="#cfd4da", edgecolor="white", linewidth=0.4)
        top = counts.max()
        # Tallest marker on the left, so no marker line runs through a label to its left.
        ordered = sorted(cell["marks"].items(), key=lambda kv: -kv[1][0])
        for level, (label, (value, color)) in enumerate(ordered):
            y = top * (1.08 + 0.11 * level)
            ax.plot([value, value], [0, y], color=color, lw=1.6)
            ax.text(value, y, f" {label} {value:.1%}", fontsize=7.6, va="center", ha="left", color=INK)
        ax.set_ylim(0, top * (1.14 + 0.11 * len(ordered)))
        ax.set_xlim(bins[0], bins[-1] + (bins[-1] - bins[0]) * 0.12)
        ax.set_title(cell["heading"], loc="left", fontsize=10, pad=6)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("CAGR")
    for ax in axes.ravel()[len(cells):]:
        ax.set_visible(False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_intervals(table: pd.DataFrame, colors: dict[str, str], path: Path, title: str, subtitle: str) -> None:
    """Point estimate and confidence interval per series, one panel per statistic."""
    stats = [("cagr", "CAGR", True), ("sharpe", "Sharpe ratio", False), ("max_dd", "Maximum drawdown", True)]
    names = list(dict.fromkeys(table["series"]))
    fig, axes = plt.subplots(1, len(stats), figsize=(15, 0.36 * len(names) + 2.4), sharey=True)
    height = 0.36 * len(names) + 2.4
    fig.subplots_adjust(left=0.15, right=0.98, top=1 - 1.15 / height, bottom=0.55 / height, wspace=0.08)
    fig.text(0.02, 0.98, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.98 - 0.33 / height, "\n".join(textwrap.wrap(subtitle, 190)), fontsize=8, color=INK_2,
             va="top", linespacing=1.45)
    ys = np.arange(len(names))[::-1]
    for ax, (stat, label, pct) in zip(axes, stats):
        sub = table[table["stat"] == stat].set_index("series").loc[names]
        for y, name in zip(ys, names):
            row = sub.loc[name]
            ax.plot([row["lo"], row["hi"]], [y, y], color=colors.get(name, NEUTRAL), lw=2, alpha=0.55)
            ax.plot(row["estimate"], y, "o", color=colors.get(name, NEUTRAL), ms=6.5, mec="white", mew=1.2)
            text = f"{row['estimate']:.1%}" if pct else f"{row['estimate']:.2f}"
            ax.text(row["hi"], y, f"  {text}", va="center", fontsize=7.6, color=INK)
        ax.set_title(label, loc="left", fontsize=10, pad=6)
        ax.grid(True, axis="x", color=GRID, lw=0.7)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.margins(x=0.14)
        if pct:
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(names, color=INK)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_aftertax(table: pd.DataFrame, path: Path, title: str, subtitle: str) -> None:
    """Dumbbell per strategy: pre-tax CAGR against after-tax CAGR (after final liquidation)."""
    names = table.index.tolist()
    height = 0.42 * len(names) + 2.3
    fig, ax = plt.subplots(figsize=(11, height))
    fig.subplots_adjust(left=0.2, right=0.96, top=1 - 1.25 / height, bottom=0.6 / height)
    fig.text(0.02, 0.98, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.98 - 0.33 / height, "\n".join(textwrap.wrap(subtitle, 150)), fontsize=8, color=INK_2,
             va="top", linespacing=1.45)
    ys = np.arange(len(names))[::-1]
    for y, name in zip(ys, names):
        pre, post = table.at[name, "cagr_pretax"], table.at[name, "cagr_aftertax"]
        ax.plot([post, pre], [y, y], color=AXIS, lw=2)
        ax.plot(pre, y, "o", color=BLUE, ms=8, mec="white", mew=1.2, label="Before tax" if y == ys[0] else None)
        ax.plot(post, y, "o", color=ORANGE, ms=8, mec="white", mew=1.2,
                label="After tax, liquidated" if y == ys[0] else None)
        ax.text(pre, y, f"   {pre:.1%}", va="center", ha="left", fontsize=7.8)
        ax.text(post, y, f"{post:.1%}   ", va="center", ha="right", fontsize=7.8)
    ax.set_yticks(ys)
    ax.set_yticklabels(names, color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(True, axis="x", color=GRID, lw=0.7)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.margins(x=0.12)
    ax.set_xlabel("CAGR")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)
