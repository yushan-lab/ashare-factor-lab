from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.baostock_mapping import (
    baostock_code_to_symbol,
    merge_baostock_raw_adjusted,
    normalize_baostock_history,
)


def test_baostock_code_to_symbol_removes_market_prefix() -> None:
    assert baostock_code_to_symbol("sh.600000") == "600000"
    assert baostock_code_to_symbol("sz.000001") == "000001"


def test_empty_numeric_strings_become_nan() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2024-01-02"],
            "code": ["sz.000001"],
            "open": [""],
            "high": ["10.5"],
            "low": ["9.9"],
            "close": ["10.2"],
            "preclose": ["10.0"],
            "volume": ["100"],
            "amount": ["1000"],
            "turn": [""],
            "tradestatus": ["1"],
            "pctChg": ["2.0"],
            "peTTM": [""],
            "pbMRQ": ["1.2"],
            "psTTM": ["2.3"],
            "pcfNcfTTM": ["3.4"],
            "isST": ["0"],
        }
    )

    mapped = normalize_baostock_history(raw, adjusted=False)

    assert pd.isna(mapped.loc[0, "open"])
    assert pd.isna(mapped.loc[0, "turnover_rate"])


def test_st_and_suspended_rows_are_not_tradable() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "code": ["sz.000001", "sz.000001"],
            "open": ["10", "10"],
            "high": ["11", "11"],
            "low": ["9", "9"],
            "close": ["10.2", "10.3"],
            "preclose": ["10", "10.2"],
            "volume": ["100", "100"],
            "amount": ["1000", "1000"],
            "turn": ["1.0", "1.0"],
            "tradestatus": ["1", "0"],
            "pctChg": ["2.0", "1.0"],
            "peTTM": ["10", "10"],
            "pbMRQ": ["1", "1"],
            "psTTM": ["2", "2"],
            "pcfNcfTTM": ["3", "3"],
            "isST": ["1", "0"],
        }
    )

    mapped = normalize_baostock_history(raw, adjusted=False)

    assert mapped["is_tradable"].tolist() == [False, False]


def test_suspended_empty_volume_and_amount_become_zero() -> None:
    raw = _history_df(open_value="10")
    raw.loc[0, "volume"] = ""
    raw.loc[0, "amount"] = ""
    raw.loc[0, "tradestatus"] = "0"

    mapped = normalize_baostock_history(raw, adjusted=False)

    assert mapped.loc[0, "volume"] == 0.0
    assert mapped.loc[0, "amount"] == 0.0
    assert bool(mapped.loc[0, "is_tradable"]) is False


def test_raw_and_adjusted_dates_merge() -> None:
    raw = normalize_baostock_history(_history_df(open_value="10"), adjusted=False)
    adjusted = normalize_baostock_history(_history_df(open_value="20"), adjusted=True)

    merged = merge_baostock_raw_adjusted(raw, adjusted)

    assert merged.loc[0, "open"] == 10.0
    assert merged.loc[0, "adj_open"] == 20.0


def _history_df(open_value: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2024-01-02"],
            "code": ["sz.000001"],
            "open": [open_value],
            "high": ["21" if open_value == "20" else "11"],
            "low": ["19" if open_value == "20" else "9"],
            "close": ["20.2" if open_value == "20" else "10.2"],
            "preclose": ["20" if open_value == "20" else "10"],
            "volume": ["100"],
            "amount": ["1000"],
            "turn": ["1.0"],
            "tradestatus": ["1"],
            "pctChg": ["2.0"],
            "peTTM": ["10"],
            "pbMRQ": ["1"],
            "psTTM": ["2"],
            "pcfNcfTTM": ["3"],
            "isST": ["0"],
        }
    )
