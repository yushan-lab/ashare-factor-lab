from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.universe import expand_membership, select_pilot_symbols


def test_select_pilot_symbols_uses_latest_snapshot_and_weight_order() -> None:
    snapshots = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2025-06-30", "2025-12-31", "2025-12-31"]),
            "symbol": ["000003", "000002", "000001"],
            "name": ["C", "B", "A"],
            "industry": ["i", "i", "i"],
            "free_float_market_cap": [1.0, 1.0, 1.0],
            "total_market_cap": [1.0, 1.0, 1.0],
            "index_weight": [0.1, 0.2, 0.3],
        }
    )

    assert select_pilot_symbols(snapshots, "2025-12-31", 2) == ["000001", "000002"]


def test_snapshot_effective_from_next_trading_session() -> None:
    snapshots = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2023-01-02"]),
            "symbol": ["000001"],
            "industry": ["bank"],
            "total_market_cap": [1.0],
            "index_weight": [0.1],
        }
    )
    calendar = pd.to_datetime(["2023-01-02", "2023-01-03", "2023-01-04"])

    membership = expand_membership(snapshots, calendar, "2023-01-02", "2023-01-04")

    assert membership["date"].tolist() == [pd.Timestamp("2023-01-03"), pd.Timestamp("2023-01-04")]
    assert membership["source_snapshot_date"].unique().tolist() == [pd.Timestamp("2023-01-02")]


def test_future_snapshot_change_does_not_affect_earlier_membership() -> None:
    base = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2023-01-02", "2023-01-05"]),
            "symbol": ["000001", "000002"],
            "industry": ["bank", "tech"],
            "total_market_cap": [1.0, 2.0],
            "index_weight": [0.1, 0.2],
        }
    )
    changed_future = base.copy()
    changed_future.loc[1, "symbol"] = "000003"
    calendar = pd.to_datetime(["2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"])

    first = expand_membership(base, calendar, "2023-01-02", "2023-01-04")
    second = expand_membership(changed_future, calendar, "2023-01-02", "2023-01-04")

    pd.testing.assert_frame_equal(first, second)


def test_future_snapshot_is_not_backfilled_to_past_dates() -> None:
    snapshots = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2023-01-05"]),
            "symbol": ["000002"],
            "industry": ["tech"],
            "total_market_cap": [2.0],
            "index_weight": [0.2],
        }
    )
    calendar = pd.to_datetime(["2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"])

    membership = expand_membership(snapshots, calendar, "2023-01-03", "2023-01-04")

    assert membership.empty
