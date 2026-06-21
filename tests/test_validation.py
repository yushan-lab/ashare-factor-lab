from __future__ import annotations

import pandas as pd
import pytest

from ashare_factor_lab.data.validation import raise_on_errors, validate_panel


def make_valid_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "symbol": ["000001", "000001"],
            "open": [10.0, 10.2],
            "high": [10.5, 10.4],
            "low": [9.8, 10.0],
            "close": [10.2, 10.1],
            "volume": [1000, 1200],
            "amount": [10200.0, 12120.0],
            "is_tradable": [True, True],
        }
    )


def issue_codes(panel: pd.DataFrame) -> set[str]:
    return {issue.code for issue in validate_panel(panel)}


def test_validate_panel_reports_missing_required_columns() -> None:
    panel = make_valid_panel().drop(columns=["volume"])

    assert "missing_required_columns" in issue_codes(panel)


def test_validate_panel_reports_duplicate_date_symbol() -> None:
    panel = pd.concat([make_valid_panel(), make_valid_panel().iloc[[0]]], ignore_index=True)

    assert "duplicate_date_symbol" in issue_codes(panel)


def test_validate_panel_reports_empty_date_or_symbol() -> None:
    panel = make_valid_panel()
    panel.loc[0, "symbol"] = ""

    assert "empty_date_or_symbol" in issue_codes(panel)


def test_validate_panel_reports_non_positive_or_non_finite_ohlc() -> None:
    panel = make_valid_panel()
    panel.loc[0, "open"] = 0.0

    assert "invalid_ohlc_values" in issue_codes(panel)


def test_validate_panel_reports_ohlc_relationship_errors() -> None:
    panel = make_valid_panel()
    panel.loc[0, "low"] = 10.3

    assert "invalid_ohlc_bounds" in issue_codes(panel)


def test_validate_panel_reports_negative_volume() -> None:
    panel = make_valid_panel()
    panel.loc[0, "volume"] = -1

    assert "invalid_volume" in issue_codes(panel)


def test_validate_panel_reports_negative_amount() -> None:
    panel = make_valid_panel()
    panel.loc[0, "amount"] = -1.0

    assert "invalid_amount" in issue_codes(panel)


def test_validate_panel_reports_non_bool_is_tradable() -> None:
    panel = make_valid_panel()
    panel["is_tradable"] = panel["is_tradable"].astype(object)
    panel.loc[0, "is_tradable"] = 1

    assert "invalid_is_tradable" in issue_codes(panel)


def test_validate_panel_reports_unsorted_symbol_dates() -> None:
    panel = make_valid_panel().iloc[::-1].reset_index(drop=True)

    assert "unsorted_symbol_dates" in issue_codes(panel)


def test_validate_panel_warns_for_nontradable_rows_with_volume() -> None:
    panel = make_valid_panel()
    panel.loc[0, "is_tradable"] = False
    panel.loc[0, "volume"] = 100

    issues = validate_panel(panel)

    assert any(
        issue.code == "nontradable_with_volume" and issue.severity == "warning"
        for issue in issues
    )


def test_raise_on_errors_ignores_warnings() -> None:
    panel = make_valid_panel()
    panel.loc[0, "is_tradable"] = False
    panel.loc[0, "volume"] = 100

    raise_on_errors(validate_panel(panel))


def test_raise_on_errors_raises_for_errors() -> None:
    panel = make_valid_panel()
    panel.loc[0, "volume"] = -1

    with pytest.raises(ValueError, match="invalid_volume"):
        raise_on_errors(validate_panel(panel))
