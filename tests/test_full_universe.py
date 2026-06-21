from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.full_universe import build_membership_layers, build_symbol_master


def test_symbol_master_comes_from_all_historical_symbols_not_latest_only() -> None:
    snapshots = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2014-01-31", "2025-12-31"]),
            "symbol": ["000001", "000002"],
            "name": ["A", "B"],
            "constituent_source": ["hs300", "csi500"],
        }
    )
    membership = pd.DataFrame(
        {
            "date": pd.to_datetime(["2014-02-03", "2025-12-31"]),
            "symbol": ["000001", "000002"],
            "source_snapshot_date": pd.to_datetime(["2014-01-31", "2025-12-31"]),
        }
    )
    stock_basic = pd.DataFrame(
        {
            "code": ["sz.000001", "sz.000002"],
            "code_name": ["A", "B"],
            "ipoDate": ["1991-01-01", "1992-01-01"],
            "outDate": ["", ""],
            "type": ["1", "1"],
            "status": ["1", "1"],
        }
    )

    master = build_symbol_master(snapshots, membership, stock_basic)

    assert master["symbol"].tolist() == ["000001", "000002"]
    assert master["selected_for_full_download"].tolist() == [True, True]
    assert master.set_index("symbol").loc["000001", "first_membership_date"] == pd.Timestamp("2014-02-03")


def test_raw_and_effective_membership_are_separate_and_adjustments_recorded() -> None:
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-04"]),
            "symbol": ["000001", "000001", "000001"],
            "is_member": [True, True, True],
            "source_snapshot_date": pd.to_datetime(["2019-12-31"] * 3),
        }
    )
    stock_basic = pd.DataFrame(
        {
            "code": ["sz.000001"],
            "code_name": ["A"],
            "ipoDate": ["2019-01-01"],
            "outDate": ["2020-01-02"],
            "type": ["1"],
            "status": ["0"],
        }
    )

    layers = build_membership_layers(raw, stock_basic)

    assert len(layers.raw_daily) == 3
    assert layers.effective_daily["date"].tolist() == [pd.Timestamp("2020-01-02")]
    adjustment = layers.adjustments.loc[layers.adjustments["adjustment_reason"].eq("after_delist")].iloc[0]
    assert adjustment["original_is_member"] is True
    assert adjustment["effective_is_member"] is False
    assert adjustment["out_date"] == pd.Timestamp("2020-01-02")
