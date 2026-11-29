# Momentum Lab

A small quant research stack in one Python package: a nightly data pipeline for about 600
stocks, eight momentum strategies tracked live, lot-level after-tax accounting, and a
robustness suite (random portfolios, bootstrap confidence intervals, deflated Sharpe ratio).

It is separate from the plugins in this repository; nothing here is loaded by Claude.

> **Read this before reading any number it prints.** The universe is *today's* members of
> the S&P 500, DAX, MDAX and TecDAX, applied to the whole history. Companies that left an
> index or went bankrupt are missing, so every strategy, and even a random portfolio, looks
> far better than it could have been traded. The backtest is a teaching instrument for
> telling real effects from artefacts, not a track record.

## Quick start

```bash
cd momentum-lab
pip install -e ".[dev]"
python -m momentum_lab nightly      # download, backtest, tax, robustness, live, report
open output/report.md               # tables plus the four charts
pytest                              # 56 offline tests
```

The first `nightly` downloads the full history (about a minute, 90 MB in `data/`). Later
runs fetch only the new sessions.

| Command | What it does |
|---|---|
| `universe` | Re-scrape today's index members from Wikipedia into `universe/constituents.csv` |
| `update` | Fetch new sessions for every symbol and the USD/EUR reference rate |
| `backtest` | Run the strategies; statistics, daily values, holdings history, `backtest.png` |
| `aftertax` | Lot-level accounts before and after tax, reconciled to the backtest |
| `robustness` | Random portfolios, bootstrap intervals, deflated Sharpe ratio |
| `live` | Current holdings, the next trade list, ledger check |
| `nightly` | All of the above, then `output/report.md` (`--skip-update`, `--skip-robustness`) |

Settings live in `momentum_lab/config.py`. To change them without editing code, put the
fields you want to override in `config.toml` (or pass `--config file.toml`):

```toml
cost_bps = 20
sizes = [10, 20, 50]
initial_capital = 50000

[tax]
threshold_dkk = 158800    # Danish rules (the default) with a married couple's threshold
# regime = "de"           # or German rules instead; allowance = 2000 for joint filers
```

## What is computed

**Strategies.** Winners and Losers, N = 10 and 20, lookback 6 and 3 months: at each
quarter-end the N names with the highest (lowest) total return over the lookback are held
in equal weights until the next rebalance. The signal uses prices up to the last session of
the quarter; trades fill at the next session's close; 10 bp is charged on traded value and
paid out of the portfolio. Everything is in EUR: US prices are converted at the ECB
reference rate published by the Bundesbank (fixed at 14:15 CET, so not simultaneous with
the US close). Benchmarks are SPY in EUR and the DAX performance index.

**Data and its repairs.** Bars come from Yahoo Finance. Yahoo's adjusted close is *not*
used: it contains corporate-action errors that show up as fake one-day returns, and a
momentum ranking picks those up. Total return is rebuilt from the split-adjusted close and
the dividend list, after three repairs (`panel.py`):

| Rule | Defect | Example |
|---|---|---|
| R1 | A distribution on the day of a reverse split is quoted in pre-split shares | Expedia 2011-12-21: -34% in the adjusted close, +2% in fact |
| R2 | A spin-off is booked both as a split ratio and as a dividend | Danaher 2016-07-05: +61% in the adjusted close, +4% in fact |
| R3 | A dividend that is simply wrong (yield above 8% with a day return beyond 20%) is capped at the observed price drop | PVA TePla 2013-06-20: a 1.00 dividend on a 1.95 stock |

A name can only be ranked if it actually traded through the lookback (a bar on at least 80%
of sessions, volume on at least 90% of bars, a trade within five sessions of both ends).
That keeps out histories Yahoo back-filled with stale quotes. Each run lists the repairs in
`output/data_repairs.csv` and reports what the strategies would have shown on the raw
adjusted close (`final_raw_yahoo` in `backtest_stats.csv`).

**After tax** (`aftertax.py`). A second, independent engine holds shares instead of
multiplying return indices: it receives cash dividends, reinvests them, and sells tax lots.
Before tax it must reproduce the fast engine, and the report prints the gap. Two regimes are
built in, each applying today's rules to the whole history as a what-if:

| | Denmark (default, `regime = "dk"`) | Germany (`regime = "de"`) |
|---|---|---|
| Rate | 27% on the first DKK 79,400 of yearly share income (2026), 42% above; double threshold for a married couple | 26.375% flat (25% plus solidarity surcharge) |
| Allowance | none | EUR 1,000 a year |
| Cost basis | average purchase price (gennemsnitsmetoden) | FIFO |
| Losses | carried forward, offset later gains and dividends on listed shares | carried forward, offset later share gains only |
| Payment | nothing withheld on gains; the year's tax is paid at the turn of the year out of the portfolio | withheld at each sale and dividend, refunded within the year when a loss follows |
| Benchmark fund | equity ETF taxed every year on its change in value (lagerprincip) | 30% partial exemption, taxed on distributions and at exit |

The reported account value is always net of tax that is owed but not yet paid. Not modelled:
foreign dividend withholding and its credit, church tax, earlier years' rates and
thresholds, transfers between spouses, other share income using up the lower bracket, the
Danish Aktiesparekonto (17%, capped deposits) and the German Vorabpauschale. The account
runs in EUR; the Danish threshold is converted at the krone's central rate of 7.46038 per
euro, to which it is pegged. Because brackets and allowances are fixed amounts, results
depend on `initial_capital` (default EUR 100,000, about DKK 746,000).

**Robustness** (`robustness.py`).

- *Random portfolios.* 1,000 portfolios per configuration draw N names at random from the
  same eligible universe, on the same schedule, with the same cost model. This is the fair
  comparison in a survivorship-biased universe, where even random picks beat the index.
- *Bootstrap.* Stationary block bootstrap (Politis-Romano, mean block 21 sessions, 2,000
  resamples) of daily returns: 95% intervals for CAGR, Sharpe and maximum drawdown, and for
  the difference between pairs (winners minus losers, strategy minus equal-weight universe)
  resampled with the same blocks.
- *Deflated Sharpe ratio* (Bailey and Lopez de Prado, 2014). The eight strategies are judged
  against the best Sharpe expected from a grid of 50 skill-less variants (five lookbacks,
  five sizes, both sides), on monthly returns, both in absolute terms and as active return
  over the equal-weight universe. The second strips out most of the survivorship lift.

The Sharpe ratio uses a zero risk-free rate throughout.

**Live** (`live.py`). The latest rebalance is the current portfolio; `live_holdings.csv`
shows it with drifted weights and `live_preview.csv` shows the trade list as if the signal
were taken at the latest close. The ranking becomes final once the last weekday of the
quarter has passed. Every rebalance decision is frozen in `data/live/ledger.json` the first
time it is seen; later runs report any past rebalance that no longer recomputes to the
frozen holdings, which means the data behind it was revised.

## Running it every night

`.github/workflows/momentum-lab-nightly.yml` runs `nightly` on weekdays after the US close,
keeps `data/` in the Actions cache and uploads `output/` as an artifact. The run fails if
more than 5% of symbols or a benchmark cannot be updated. Two things to know: Yahoo
sometimes rate-limits cloud runner addresses, and the Actions cache is evicted after seven
days without use, which would reset the ledger to a fresh back-fill. For a durable ledger
run the same command from cron on a machine with a persistent `data/` directory:

```cron
30 23 * * 1-5  cd /path/to/momentum-lab && python -m momentum_lab nightly >> nightly.log 2>&1
```

## Layout

```
momentum_lab/
  config.py       settings and the strategy grid
  universe.py     index members -> Yahoo tickers
  data.py         Yahoo bars and Bundesbank FX, incremental parquet cache
  panel.py        EUR panels, corporate-action repairs, eligibility
  backtest.py     schedule, momentum ranking, fast total-return engine
  aftertax.py     lot-level account and tax ledger
  robustness.py   random portfolios, bootstrap, deflated Sharpe
  live.py         holdings, trade preview, frozen ledger
  plots.py        the four charts
  pipeline.py     the steps behind each command, report.md
universe/constituents.csv   the frozen universe snapshot (edit or re-scrape)
tests/                      offline tests, no network
```

## Known limits

- Survivorship bias, as above. Fixing it needs point-in-time index membership and prices
  for delisted names, which the free sources used here do not provide.
- Executions fill at the close with a flat 10 bp; no market impact, no bid-ask model, and a
  market that is closed on the execution day trades at its last close.
- A name that stops trading while held keeps its last price until the next rebalance.
- The universe snapshot comes from Wikipedia tables; `universe` validates member counts but
  a stale table can still slip a wrong ticker in. Symbols Yahoo does not know are reported
  by `update` and skipped.
- Yahoo data is for personal research use; check its terms before any other use.
