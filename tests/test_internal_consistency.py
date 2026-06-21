from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.internal_consistency import check_internal_consistency


def test_raw_preclose_pct_change_consistency_detects_violation(tmp_path) -> None:
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "symbol": ["000001", "000001"],
            "close": [10.0, 11.0],
            "preclose": [10.0, 10.0],
            "pct_change": [0.0, 0.20],
            "adj_close": [10.0, 11.0],
            "adj_open": [10.0, 10.8],
            "adj_high": [10.1, 11.2],
            "adj_low": [9.9, 10.7],
            "open": [10.0, 10.8],
            "high": [10.1, 11.2],
            "low": [9.9, 10.7],
            "volume": [1000000, 1000000],
            "amount": [10000000, 11000000],
            "turnover_rate": [0.01, 0.01],
        }
    )

    result = check_internal_consistency(panel, output_dir=tmp_path)

    assert result["summary"]["violation_count"] == 1
    assert result["violations"].iloc[0]["code"] == "pct_change_mismatch"
    assert (tmp_path / "summary.json").exists()
