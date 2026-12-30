import pandas as pd
import pytest

from src import gas


def test_release_is_the_next_wednesday():
    assert gas.release_date(pd.Timestamp("2026-12-22")) == pd.Timestamp("2026-12-23")  # Tuesday
    assert gas.release_date(pd.Timestamp("2026-12-23")) == pd.Timestamp("2026-12-30")  # Wednesday


def test_only_prices_released_before_the_origin_day_are_used():
    days = pd.bdate_range("2026-12-01", "2026-12-22")
    prices = pd.Series(range(len(days)), index=days, dtype=float)
    on_release_day, day_after = pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-25")  # origins 12-23 and 12-24
    out = gas.gas_features(prices, pd.DatetimeIndex([on_release_day, day_after]))
    assert out.loc[on_release_day, "gas_last"] == prices["2026-12-15"]
    assert out.loc[day_after, "gas_last"] == prices["2026-12-22"]


def test_errors_never_show_the_key():
    def fail(url, params, timeout):
        raise gas.requests.ConnectionError(f"{url}?api_key={params['api_key']}")

    with pytest.raises(RuntimeError) as err:
        gas.fetch_henry_hub(pd.Timestamp("2026-01-01").date(), pd.Timestamp("2026-02-01").date(), "SECRET", get=fail)
    assert "SECRET" not in str(err.value) and err.value.__suppress_context__
