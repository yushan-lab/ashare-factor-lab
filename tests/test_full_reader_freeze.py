from __future__ import annotations

from pathlib import Path

import pandas as pd

from ashare_factor_lab.data.full_audit import compute_member_session_coverage, maybe_write_freeze_marker
from ashare_factor_lab.data.full_reader import load_market_panel


def test_partition_reader_filters_year_date_symbol_and_columns(tmp_path) -> None:
    root = tmp_path / "processed"
    for year, symbol in [(2020, "000001"), (2021, "000002")]:
        path = root / "market_panel" / f"year={year}"
        path.mkdir(parents=True)
        pd.DataFrame(
            {
                "date": [pd.Timestamp(f"{year}-01-02")],
                "symbol": [symbol],
                "close": [10.0],
                "volume": [100.0],
            }
        ).to_parquet(path / "part.parquet", index=False)

    result = load_market_panel(root, start_date="20210101", end_date="20211231", symbols=["000002"], columns=["date", "symbol", "close"])

    assert result.columns.tolist() == ["date", "symbol", "close"]
    assert result["symbol"].tolist() == ["000002"]


def test_member_session_coverage_counts_quote_and_adjusted_price() -> None:
    universe = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03"]), "symbol": ["000001", "000001"]})
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "symbol": ["000001", "000001"],
            "open": [10.0, 10.0],
            "high": [11.0, 11.0],
            "low": [9.0, 9.0],
            "close": [10.5, 10.5],
            "adj_close": [10.5, pd.NA],
            "volume": [100.0, 0.0],
            "amount": [1000.0, 0.0],
        }
    )

    coverage = compute_member_session_coverage(panel, universe)

    assert coverage["member_session_quote_coverage"] == 0.5
    assert coverage["member_session_adjusted_price_coverage"] == 0.5


def test_freeze_marker_not_written_when_coverage_fails(tmp_path) -> None:
    manifest = {"dataset_id": "baostock_hs300_csi500_2014_2025_v1", "real_data": True}
    audit = {"error_count": 0, "metrics": {"member_session_quote_coverage": 0.98, "member_session_adjusted_price_coverage": 1.0}}

    written = maybe_write_freeze_marker(tmp_path, manifest, audit)

    assert written is False
    assert not (tmp_path / "FROZEN").exists()
