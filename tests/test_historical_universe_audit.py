from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.baostock_universe import expand_baostock_membership
from ashare_factor_lab.data.historical_universe import audit_historical_universe


def test_missing_past_snapshot_is_not_filled_from_future() -> None:
    snapshots = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2024-01-31"]),
            "symbol": ["000001"],
            "name": ["A"],
            "universe": ["hs300_csi500_union"],
            "constituent_source": ["hs300"],
            "industry": ["i1"],
            "source": ["baostock"],
        }
    )
    calendar = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-31", "2024-02-01"])

    membership, _ = expand_baostock_membership(snapshots, calendar, "20240101", "20240201")

    assert membership["date"].tolist() == [pd.Timestamp("2024-02-01")]


def test_ipo_before_membership_is_an_error(tmp_path) -> None:
    snapshots = _snapshots(["2024-01-31"], ["000001"])
    membership = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-02-01")],
            "symbol": ["000001"],
            "is_member": [True],
            "source_snapshot_date": [pd.Timestamp("2024-01-31")],
        }
    )
    stock_basic = pd.DataFrame(
        {
            "code": ["sz.000001"],
            "code_name": ["A"],
            "ipoDate": ["2024-02-05"],
            "outDate": [""],
            "type": ["1"],
            "status": ["1"],
        }
    )

    result = audit_historical_universe(snapshots, membership, stock_basic, output_dir=tmp_path)

    assert result["metrics"]["ipo_pre_membership_count"] == 1
    assert any(issue["code"] == "membership_before_ipo" for issue in result["errors"])


def test_all_snapshot_hashes_identical_is_error(tmp_path) -> None:
    snapshots = _snapshots(["2024-01-31", "2024-02-29"], ["000001", "000001"])
    membership = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-02-01", "2024-03-01"]),
            "symbol": ["000001", "000001"],
            "is_member": [True, True],
            "source_snapshot_date": pd.to_datetime(["2024-01-31", "2024-02-29"]),
        }
    )

    result = audit_historical_universe(snapshots, membership, pd.DataFrame(), output_dir=tmp_path)

    assert result["metrics"]["snapshot_count"] == 2
    assert result["metrics"]["unique_snapshot_hash_count"] == 1
    assert any(issue["code"] == "all_snapshot_hashes_identical" for issue in result["errors"])


def _snapshots(dates: list[str], symbols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(dates),
            "symbol": symbols,
            "name": ["A"] * len(symbols),
            "universe": ["hs300_csi500_union"] * len(symbols),
            "constituent_source": ["hs300"] * len(symbols),
            "industry": ["i1"] * len(symbols),
            "source": ["baostock"] * len(symbols),
        }
    )
