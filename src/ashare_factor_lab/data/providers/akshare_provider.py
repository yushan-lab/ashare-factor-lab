"""Thin AKShare provider wrapper."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class BenchmarkResult:
    data: pd.DataFrame
    endpoint: str


class AkshareProvider:
    """Wrapper around AKShare endpoints used by Phase 2A."""

    def __init__(self) -> None:
        import akshare as ak  # noqa: PLC0415

        self._ak = ak

    @property
    def version(self) -> str:
        return str(getattr(self._ak, "__version__", "unknown"))

    def universe_hist(self, index_code: str) -> pd.DataFrame:
        return self._ak.index_detail_hist_cni(symbol=index_code)

    def index_all_cni(self) -> pd.DataFrame:
        return self._ak.index_all_cni()

    def universe_adjustments(self, index_code: str) -> pd.DataFrame:
        return self._ak.index_detail_hist_adjust_cni(symbol=index_code)

    def stock_hist(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str,
    ) -> pd.DataFrame:
        return self._ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )

    def benchmark(self, index_code: str, start_date: str, end_date: str) -> BenchmarkResult:
        primary_symbol = f"sz{index_code}" if index_code.startswith(("3", "0")) else f"sh{index_code}"
        try:
            data = self._ak.stock_zh_index_daily_em(
                symbol=primary_symbol,
                start_date=start_date,
                end_date=end_date,
            )
            return BenchmarkResult(data=data, endpoint="stock_zh_index_daily_em")
        except Exception:
            try:
                data = self._ak.index_zh_a_hist(
                    symbol=index_code,
                    period="daily",
                    start_date=start_date,
                    end_date=end_date,
                )
                return BenchmarkResult(data=data, endpoint="index_zh_a_hist")
            except Exception:
                data = self._ak.index_hist_cni(
                    symbol=index_code,
                    start_date=start_date,
                    end_date=end_date,
                )
                return BenchmarkResult(data=data, endpoint="index_hist_cni")
