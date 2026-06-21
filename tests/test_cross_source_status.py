from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.cross_source_v2 import summarize_cross_source_comparison


def test_cross_source_minor_differences_are_separate_from_exact_matches() -> None:
    frame = pd.DataFrame(
        {
            "close": [10.0, 11.0],
            "ak_close": [10.0, 11.0],
            "volume": [1000.0, 2000.0],
            "ak_volume": [1002.0, 2001.0],
            "amount": [10000.0, 22000.0],
            "ak_amount": [10000.5, 22000.0],
            "endpoint": ["stock_zh_a_daily", "stock_zh_a_daily"],
            "symbol": ["000001", "000001"],
        }
    )

    summary = summarize_cross_source_comparison(frame, endpoint_errors=[])

    assert summary["status"] == "passed_with_minor_source_differences"
    assert summary["close_exact_match_rate"] == 1.0
    assert summary["volume_exact_match_rate"] == 0.0
    assert summary["volume_tolerance_match_rate"] == 1.0
    assert summary["max_volume_absolute_difference"] == 2.0
