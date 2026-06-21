from __future__ import annotations

import pandas as pd
import pytest

from ashare_factor_lab.data.medium_pilot import select_medium_pilot_symbols


def test_medium_pilot_selection_rejects_empty_historical_universe() -> None:
    with pytest.raises(ValueError, match="empty_historical_universe"):
        select_medium_pilot_symbols(pd.DataFrame(), max_symbols=100)


def test_medium_pilot_selection_is_deterministic_and_uses_historical_years() -> None:
    snapshots = pd.concat(
        [
            _snapshot("2014-12-31", range(1, 31)),
            _snapshot("2020-12-31", range(21, 61)),
            _snapshot("2025-12-31", range(51, 91)),
            _snapshot("2024-12-31", range(10, 40)),
        ],
        ignore_index=True,
    )

    first = select_medium_pilot_symbols(snapshots, max_symbols=50)
    second = select_medium_pilot_symbols(snapshots, max_symbols=50)

    assert first == second
    assert len(first) == 50
    assert "000001" in first
    assert "000051" in first


def _snapshot(date: str, numbers: range) -> pd.DataFrame:
    symbols = [f"{number:06d}" for number in numbers]
    return pd.DataFrame(
        {
            "snapshot_date": [pd.Timestamp(date)] * len(symbols),
            "symbol": symbols,
            "name": symbols,
            "universe": ["hs300_csi500_union"] * len(symbols),
            "constituent_source": ["hs300"] * len(symbols),
            "industry": ["i"] * len(symbols),
            "source": ["baostock"] * len(symbols),
        }
    )
