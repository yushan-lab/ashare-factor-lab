from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.audit import audit_real_panel


def make_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-03", "2023-01-04"]),
            "symbol": ["000001", "000001"],
            "open": [10.0, 10.1],
            "high": [10.5, 10.6],
            "low": [9.8, 9.9],
            "close": [10.2, 10.3],
            "adj_open": [20.0, 20.2],
            "adj_high": [21.0, 21.2],
            "adj_low": [19.6, 19.8],
            "adj_close": [20.4, 20.6],
            "volume": [1200, 1300],
            "amount": [12240.0, 13390.0],
            "turnover_rate": [0.035, 0.036],
            "is_tradable": [True, True],
            "source": ["akshare", "akshare"],
        }
    )


def make_universe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-03", "2023-01-04"]),
            "symbol": ["000001", "000001"],
            "is_member": [True, True],
            "source_snapshot_date": pd.to_datetime(["2022-12-30", "2022-12-30"]),
            "industry": ["bank", "bank"],
            "market_cap": [1.0, 1.0],
            "index_weight": [0.1, 0.1],
        }
    )


def test_audit_detects_duplicate_rows(tmp_path) -> None:
    panel = pd.concat([make_panel(), make_panel().iloc[[0]]], ignore_index=True)

    result = audit_real_panel(panel, make_universe(), output_dir=tmp_path)

    assert result.metrics["duplicate_date_symbol"] == 2
    assert any(error["code"] == "duplicate_date_symbol" for error in result.errors)


def test_audit_detects_invalid_ohlc(tmp_path) -> None:
    panel = make_panel()
    panel.loc[0, "high"] = 9.0

    result = audit_real_panel(panel, make_universe(), output_dir=tmp_path)

    assert result.metrics["invalid_ohlc_count"] == 1
    assert any(error["code"] == "invalid_ohlc" for error in result.errors)


def test_audit_detects_negative_volume(tmp_path) -> None:
    panel = make_panel()
    panel.loc[0, "volume"] = -1

    result = audit_real_panel(panel, make_universe(), output_dir=tmp_path)

    assert result.metrics["invalid_volume_amount_count"] == 1
    assert any(error["code"] == "invalid_volume_amount" for error in result.errors)
