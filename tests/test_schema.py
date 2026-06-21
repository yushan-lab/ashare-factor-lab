from __future__ import annotations

import pandas as pd
import pytest

from ashare_factor_lab.data.schema import assert_panel_schema, canonicalize_panel


def make_valid_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-02"]),
            "symbol": ["000001", "000002"],
            "open": [10.0, 20.0],
            "high": [10.5, 21.0],
            "low": [9.8, 19.5],
            "close": [10.2, 20.5],
            "volume": [1000, 2000],
            "amount": [10200.0, 41000.0],
            "is_tradable": [True, True],
        }
    )


def test_assert_panel_schema_rejects_missing_required_columns() -> None:
    panel = make_valid_panel().drop(columns=["amount"])

    with pytest.raises(ValueError, match="missing_required_columns"):
        assert_panel_schema(panel)


def test_assert_panel_schema_rejects_duplicate_date_symbol() -> None:
    panel = pd.concat([make_valid_panel(), make_valid_panel().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate_date_symbol"):
        assert_panel_schema(panel)


def test_assert_panel_schema_rejects_ohlc_relationship_errors() -> None:
    panel = make_valid_panel()
    panel.loc[0, "high"] = 10.0
    panel.loc[0, "close"] = 10.2

    with pytest.raises(ValueError, match="invalid_ohlc_bounds"):
        assert_panel_schema(panel)


def test_canonicalize_panel_does_not_mutate_input() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2020-01-03", "2020-01-02"],
            "symbol": ["000002", "000001"],
            "open": [20.0, 10.0],
            "high": [21.0, 10.5],
            "low": [19.5, 9.8],
            "close": [20.5, 10.2],
            "volume": [2000, 1000],
            "amount": [41000.0, 10200.0],
            "is_tradable": [1, 0],
        }
    )

    canonical = canonicalize_panel(raw)

    assert raw.loc[0, "date"] == "2020-01-03"
    assert raw.loc[0, "symbol"] == "000002"
    assert raw.loc[0, "is_tradable"] == 1
    assert canonical.loc[0, "date"] == pd.Timestamp("2020-01-02")
    assert canonical.loc[0, "symbol"] == "000001"
    assert bool(canonical.loc[0, "is_tradable"]) is False
