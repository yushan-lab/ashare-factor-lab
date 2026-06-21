"""Local market data provider implementations."""

from __future__ import annotations

from ashare_factor_lab.data.providers.base import MarketDataProvider
from ashare_factor_lab.data.providers.akshare_provider import AkshareProvider, BenchmarkResult
from ashare_factor_lab.data.providers.baostock_provider import BaostockProvider
from ashare_factor_lab.data.providers.local import LocalCSVProvider, LocalParquetProvider

__all__ = [
    "AkshareProvider",
    "BaostockProvider",
    "BenchmarkResult",
    "LocalCSVProvider",
    "LocalParquetProvider",
    "MarketDataProvider",
]
