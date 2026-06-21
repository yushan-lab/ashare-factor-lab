from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.baostock_universe import (
    build_baostock_union_snapshots,
    expand_baostock_membership,
    month_end_trading_dates,
)


def test_hs300_csi500_union_deduplicates_and_marks_both() -> None:
    snapshots, warnings = build_baostock_union_snapshots(
        snapshot_dates=pd.to_datetime(["2023-12-29"]),
        hs300_loader=lambda date: pd.DataFrame(
            {"code": ["sz.000001", "sh.600000"], "code_name": ["A", "B"]}
        ),
        csi500_loader=lambda date: pd.DataFrame(
            {"code": ["sh.600000", "sz.000002"], "code_name": ["B", "C"]}
        ),
        industry_loader=lambda date: pd.DataFrame(
            {"code": ["sz.000001", "sh.600000", "sz.000002"], "industry": ["i1", "i2", "i3"]}
        ),
    )

    assert warnings == []
    assert snapshots["symbol"].tolist() == ["000001", "000002", "600000"]
    assert snapshots.set_index("symbol").loc["600000", "constituent_source"] == "both"


def test_month_end_trading_dates_uses_last_open_day() -> None:
    trade_dates = pd.DataFrame(
        {
            "calendar_date": ["2024-01-30", "2024-01-31", "2024-02-29"],
            "is_trading_day": ["1", "0", "1"],
        }
    )

    result = month_end_trading_dates(trade_dates)

    assert result.tolist() == [pd.Timestamp("2024-01-30"), pd.Timestamp("2024-02-29")]


def test_baostock_snapshot_effective_next_trading_day() -> None:
    snapshots = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2023-12-29"]),
            "symbol": ["000001"],
            "name": ["A"],
            "universe": ["hs300_csi500_union"],
            "constituent_source": ["hs300"],
            "industry": ["i1"],
            "source": ["baostock"],
        }
    )
    calendar = pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03"])

    membership, warnings = expand_baostock_membership(snapshots, calendar, "20231229", "20240103")

    assert warnings == []
    assert membership["date"].tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


def test_future_month_snapshot_does_not_affect_past() -> None:
    base = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2023-12-29", "2024-01-31"]),
            "symbol": ["000001", "000002"],
            "name": ["A", "B"],
            "universe": ["hs300_csi500_union", "hs300_csi500_union"],
            "constituent_source": ["hs300", "csi500"],
            "industry": ["i1", "i2"],
            "source": ["baostock", "baostock"],
        }
    )
    changed = base.copy()
    changed.loc[1, "symbol"] = "000003"
    calendar = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-31", "2024-02-01"])

    first, _ = expand_baostock_membership(base, calendar, "20240101", "20240130")
    second, _ = expand_baostock_membership(changed, calendar, "20240101", "20240130")

    pd.testing.assert_frame_equal(first, second)
