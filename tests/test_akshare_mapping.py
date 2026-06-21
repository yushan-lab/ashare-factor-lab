from __future__ import annotations

import pandas as pd
import pytest

from ashare_factor_lab.data.akshare_mapping import (
    merge_raw_and_hfq_prices,
    normalize_cni_index_snapshots,
    normalize_stock_hist_raw,
)


def test_stock_hist_mapping_preserves_symbol_and_units() -> None:
    raw = pd.DataFrame(
        {
            "日期": ["2023-01-03"],
            "股票代码": ["000001"],
            "开盘": [10.0],
            "最高": [10.5],
            "最低": [9.8],
            "收盘": [10.2],
            "成交量": [12],
            "成交额": [12240.0],
            "换手率": [3.5],
        }
    )

    mapped = normalize_stock_hist_raw(raw, symbol="000001")

    assert mapped.loc[0, "symbol"] == "000001"
    assert mapped.loc[0, "volume"] == 1200
    assert mapped.loc[0, "turnover_rate"] == pytest.approx(0.035)
    assert mapped.loc[0, "source"] == "akshare"
    assert bool(mapped.loc[0, "is_tradable"]) is True


def test_raw_and_hfq_prices_merge_without_overwriting_raw_prices() -> None:
    raw = normalize_stock_hist_raw(
        pd.DataFrame(
            {
                "日期": ["2023-01-03"],
                "股票代码": ["000001"],
                "开盘": [10.0],
                "最高": [10.5],
                "最低": [9.8],
                "收盘": [10.2],
                "成交量": [12],
                "成交额": [12240.0],
                "换手率": [3.5],
            }
        ),
        symbol="000001",
    )
    hfq = pd.DataFrame(
        {
            "日期": ["2023-01-03"],
            "股票代码": ["000001"],
            "开盘": [20.0],
            "最高": [21.0],
            "最低": [19.6],
            "收盘": [20.4],
            "成交量": [12],
            "成交额": [12240.0],
            "换手率": [3.5],
        }
    )

    merged, diagnostics = merge_raw_and_hfq_prices(raw, hfq, symbol="000001")

    assert diagnostics["raw_hfq_date_mismatch_count"] == 0
    assert merged.loc[0, "open"] == 10.0
    assert merged.loc[0, "adj_open"] == 20.0
    assert merged.loc[0, "adj_close"] == 20.4


def test_raw_hfq_duplicate_dates_are_rejected() -> None:
    raw = pd.DataFrame(
        {
            "日期": ["2023-01-03", "2023-01-03"],
            "股票代码": ["000001", "000001"],
            "开盘": [10.0, 10.1],
            "最高": [10.5, 10.6],
            "最低": [9.8, 9.9],
            "收盘": [10.2, 10.3],
            "成交量": [12, 13],
            "成交额": [12240.0, 13390.0],
            "换手率": [3.5, 3.6],
        }
    )

    with pytest.raises(ValueError, match="duplicate_date_symbol"):
        normalize_stock_hist_raw(raw, symbol="000001")


def test_cni_universe_mapping_converts_units_and_weight() -> None:
    snapshots = pd.DataFrame(
        {
            "样本日期": ["2025-12-31"],
            "证券代码": ["1"],
            "证券简称": ["平安银行"],
            "行业": ["银行"],
            "自由流通市值": [10.0],
            "总市值": [20.0],
            "权重": [2.5],
        }
    )

    mapped = normalize_cni_index_snapshots(snapshots)

    assert mapped.loc[0, "symbol"] == "000001"
    assert mapped.loc[0, "free_float_market_cap"] == pytest.approx(1_000_000_000.0)
    assert mapped.loc[0, "total_market_cap"] == pytest.approx(2_000_000_000.0)
    assert mapped.loc[0, "index_weight"] == pytest.approx(0.025)
