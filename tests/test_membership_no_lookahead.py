from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.universe import expand_membership


def test_membership_uses_only_current_or_past_effective_snapshots() -> None:
    snapshots = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2023-01-02", "2023-01-06"]),
            "symbol": ["000001", "000002"],
            "industry": ["bank", "tech"],
            "total_market_cap": [1.0, 2.0],
            "index_weight": [0.1, 0.2],
        }
    )
    calendar = pd.to_datetime(
        ["2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06", "2023-01-09"]
    )

    membership = expand_membership(snapshots, calendar, "2023-01-02", "2023-01-09")

    by_date = membership.groupby("date")["symbol"].apply(list).to_dict()
    assert by_date[pd.Timestamp("2023-01-03")] == ["000001"]
    assert by_date[pd.Timestamp("2023-01-05")] == ["000001"]
    assert by_date[pd.Timestamp("2023-01-09")] == ["000002"]
