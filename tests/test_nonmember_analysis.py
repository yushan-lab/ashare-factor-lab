from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.nonmember_analysis import explain_nonmember_rows


def test_nonmember_reasons_are_classified(tmp_path) -> None:
    market = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-04", "2024-01-03"]),
            "symbol": ["000001", "000001", "000002"],
            "open": [10, 10, 10],
            "high": [11, 11, 11],
            "low": [9, 9, 9],
            "close": [10, 10, 10],
            "volume": [100, 100, 100],
            "amount": [1000, 1000, 1000],
        }
    )
    universe = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-05"]),
            "symbol": ["000001", "000002", "000002"],
            "is_member": [True, True, True],
            "source_snapshot_date": pd.to_datetime(["2023-12-29", "2023-12-29", "2024-01-04"]),
        }
    )

    result = explain_nonmember_rows(market, universe, output_dir=tmp_path)

    assert result["summary"]["nonmember_row_count"] == 3
    assert result["summary"]["reason_counts"]["before_first_membership"] == 1
    assert result["summary"]["reason_counts"]["after_membership_exit"] == 1
    assert result["summary"]["reason_counts"]["between_membership_periods"] == 1
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "report.md").exists()


def test_nonmember_row_cannot_be_signal_eligible(tmp_path) -> None:
    market = pd.DataFrame({"date": [pd.Timestamp("2024-01-02")], "symbol": ["000001"]})
    universe = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-02")],
            "symbol": ["000002"],
            "is_member": [True],
        }
    )
    eligibility = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-02")],
            "symbol": ["000001"],
            "eligible_for_signal": [True],
        }
    )

    result = explain_nonmember_rows(market, universe, eligibility=eligibility, output_dir=tmp_path)

    assert result["summary"]["signal_eligible_nonmember_count"] == 1
    assert any(issue["code"] == "nonmember_signal_eligible" for issue in result["errors"])
