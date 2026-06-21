from __future__ import annotations

import sys
from types import SimpleNamespace

import pandas as pd

from ashare_factor_lab.data.cross_source_v2 import cross_validate_panel_with_akshare


def test_akshare_eastmoney_failure_tries_sina_fallback(monkeypatch, tmp_path) -> None:
    calls: list[str] = []

    def stock_zh_a_hist(**kwargs):
        calls.append("hist")
        raise ConnectionError("remote closed")

    def stock_zh_a_daily(symbol: str, **kwargs):
        calls.append(f"daily:{symbol}")
        return pd.DataFrame(
            {
                "date": ["2024-01-02"],
                "close": [10.0],
                "volume": [100000],
                "amount": [10000.0],
            }
        )

    monkeypatch.setitem(
        sys.modules,
        "akshare",
        SimpleNamespace(stock_zh_a_hist=stock_zh_a_hist, stock_zh_a_daily=stock_zh_a_daily),
    )

    result = cross_validate_panel_with_akshare(_panel(), tmp_path, seed=42, sleep_seconds=0.0)

    assert calls == ["hist", "daily:sz000001"]
    assert result["summary"]["status"] == "passed"
    assert result["summary"]["endpoint_counts"]["stock_zh_a_daily"] == 1


def test_two_akshare_endpoints_fail_is_inconclusive(monkeypatch, tmp_path) -> None:
    def fail(*args, **kwargs):
        raise TimeoutError("network timeout")

    monkeypatch.setitem(
        sys.modules,
        "akshare",
        SimpleNamespace(stock_zh_a_hist=fail, stock_zh_a_daily=fail),
    )

    result = cross_validate_panel_with_akshare(_panel(), tmp_path, seed=42, sleep_seconds=0.0)

    assert result["summary"]["status"] == "inconclusive_network"
    assert result["summary"]["record_count"] == 0


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-02")],
            "symbol": ["000001"],
            "close": [10.0],
            "volume": [100000.0],
            "amount": [10000.0],
        }
    )
