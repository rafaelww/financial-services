import numpy as np
import pandas as pd
import pytest

from momentum_lab.data import DownloadError, _parse_rate_csv, merge_incremental, parse_chart
from momentum_lab.panel import clean_distributions, total_return_index
from momentum_lab.universe import yahoo_symbol

NY_OPEN = [1704205800, 1704292200, 1704378600]  # 2024-01-02/03/04 at 09:30 New York


def payload(stamps=NY_OPEN, close=(10.0, 11.0, 12.0), adj=(9.0, 10.0, 12.0), events=None, period=None):
    meta = {"exchangeTimezoneName": "America/New_York"}
    if period:
        meta["currentTradingPeriod"] = {"regular": period}
    result = {
        "meta": meta,
        "timestamp": list(stamps),
        "indicators": {"quote": [{"close": list(close), "volume": [100, 0, 300]}], "adjclose": [{"adjclose": list(adj)}]},
    }
    if events:
        result["events"] = events
    return {"chart": {"result": [result], "error": None}}


def test_parse_chart_indexes_by_exchange_local_session():
    df = parse_chart(payload(), now=2e9)
    assert df.index.tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")]
    assert df["close"].tolist() == [10.0, 11.0, 12.0]
    assert df["dividend"].tolist() == [0.0, 0.0, 0.0] and df["split"].tolist() == [1.0, 1.0, 1.0]


def test_parse_chart_pins_events_and_drops_empty_rows():
    events = {
        "dividends": {"x": {"amount": 0.5, "date": NY_OPEN[1]}},
        "splits": {"y": {"date": NY_OPEN[2], "numerator": 1.0, "denominator": 2.0}},
    }
    df = parse_chart(payload(close=(10.0, None, 12.0), events=events), now=2e9)
    assert df.index.tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-04")]
    assert df.loc["2024-01-04", "dividend"] == 0.5  # ex-date without a bar moves to the next session
    assert df.loc["2024-01-04", "split"] == 0.5


def test_parse_chart_drops_a_session_that_is_still_trading():
    period = {"start": NY_OPEN[2], "end": NY_OPEN[2] + 23_400}
    assert len(parse_chart(payload(period=period), now=NY_OPEN[2] + 3600)) == 2
    assert len(parse_chart(payload(period=period), now=NY_OPEN[2] + 30_000)) == 3


def test_parse_chart_rejects_an_error_payload():
    with pytest.raises(DownloadError):
        parse_chart({"chart": {"result": None, "error": {"code": "Not Found"}}})


def frame(days, close, adj=None, dividend=None, split=None):
    idx = pd.DatetimeIndex(days)
    return pd.DataFrame(
        {
            "close": close,
            "adjclose": close if adj is None else adj,
            "volume": 1.0,
            "dividend": [0.0] * len(idx) if dividend is None else dividend,
            "split": [1.0] * len(idx) if split is None else split,
        },
        index=idx,
        dtype=float,
    )


def test_merge_appends_only_when_the_overlap_is_unchanged():
    cached = frame(["2024-01-02", "2024-01-03", "2024-01-04"], [10.0, 11.0, 12.0])
    fresh = frame(["2024-01-03", "2024-01-04", "2024-01-05"], [11.0, 12.0, 13.0])
    merged = merge_incremental(cached, fresh)
    assert merged.index[-1] == pd.Timestamp("2024-01-05") and len(merged) == 4
    assert merge_incremental(cached, fresh.iloc[:2]) is cached  # nothing new

    rescaled = frame(["2024-01-03", "2024-01-04", "2024-01-05"], [11.0, 12.0, 13.0], adj=[10.5, 11.5, 13.0])
    assert merge_incremental(cached, rescaled) is None  # history was re-adjusted: refetch
    with_dividend = frame(["2024-01-03", "2024-01-04", "2024-01-05"], [11.0, 12.0, 13.0], dividend=[0, 0, 0.4])
    assert merge_incremental(cached, with_dividend) is None
    assert merge_incremental(cached, fresh.iloc[2:]) is None  # no overlap to verify against


def test_reverse_split_distribution_is_rescaled():
    # Expedia 2011-12-21: 1-for-2 reverse split plus the TripAdvisor spin-off.
    df = frame(["2011-12-20", "2011-12-21"], [57.10, 27.89], adj=[37.87, 25.17], dividend=[0, 15.125], split=[1, 0.5])
    fixed, flags = clean_distributions(df)
    assert fixed.iloc[1] == pytest.approx(30.25)
    assert flags[0]["rule"].startswith("R1")
    assert flags[0]["day_return_reported"] == pytest.approx(-0.247, abs=1e-3)
    assert flags[0]["day_return_used"] == pytest.approx(0.018, abs=1e-3)


def test_spin_off_booked_as_split_and_dividend_is_counted_once():
    # Danaher 2016-07-05 (Fortive): Yahoo's adjusted close shows +61% for the day.
    df = frame(["2016-07-01", "2016-07-05"], [68.771, 71.277], adj=[44.2, 71.277], dividend=[0, 24.56], split=[1, 1.319])
    fixed, flags = clean_distributions(df)
    assert fixed.iloc[1] == 0.0
    assert flags[0]["rule"].startswith("R2")
    assert flags[0]["yahoo_adj_return"] == pytest.approx(0.6126, abs=1e-3)


def test_implausible_dividend_is_capped_at_the_price_drop():
    # PVA TePla 2013-06-20: a 1.00 dividend on a 1.95 stock that closed at 1.90.
    df = frame(["2013-06-19", "2013-06-20"], [1.95, 1.90], adj=[0.95, 1.90], dividend=[0, 1.0])
    fixed, flags = clean_distributions(df)
    assert fixed.iloc[1] == pytest.approx(0.05)
    assert flags[0]["rule"].startswith("R3")


def test_ordinary_and_large_but_consistent_distributions_are_left_alone():
    # Keurig Dr Pepper 2018: a 103.75 special dividend on a 123.66 stock that fell to 22.19.
    df = frame(["2018-07-09", "2018-07-10", "2018-07-11"], [123.66, 22.19, 24.0], dividend=[0, 103.75, 0.15])
    fixed, flags = clean_distributions(df)
    assert fixed.tolist() == [0.0, 103.75, 0.15] and flags == []
    stock_dividend = frame(["2009-11-03", "2009-11-04"], [10.034, 9.84], dividend=[0, 0.025], split=[1, 1.0215])
    assert clean_distributions(stock_dividend)[0].iloc[1] == 0.025


def test_total_return_index_reinvests_at_the_ex_date_close():
    close = pd.Series([100.0, 98.0, 98.0])
    index = total_return_index(close, pd.Series([0.0, 2.0, 0.0]))
    np.testing.assert_allclose(index, [1.0, 1.0, 1.0])


def test_yahoo_symbol_mapping():
    assert yahoo_symbol("BRK.B", "S&P 500") == "BRK-B"
    assert yahoo_symbol("sap", "DAX") == "SAP.DE"
    assert yahoo_symbol("AIR.PA", "DAX") == "AIR.PA"


def test_bundesbank_csv_skips_headers_and_days_without_a_fixing():
    text = '﻿"",BBEX3.D.USD.EUR.BB.AC.000,FLAGS\nunit,USD,\n2003-01-01,.,No value available\n2003-01-02,1.0446,\n2003-01-03,1.0392,\n'
    rates = _parse_rate_csv(text, 0, 1)
    assert rates.to_dict() == {pd.Timestamp("2003-01-02"): 1.0446, pd.Timestamp("2003-01-03"): 1.0392}
