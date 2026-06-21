"""Local file-backed market data providers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_factor_lab.data.providers.base import MarketDataProvider
from ashare_factor_lab.data.schema import assert_panel_schema, canonicalize_panel


class _BaseLocalProvider(MarketDataProvider):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(
        self,
        start_date: Any | None = None,
        end_date: Any | None = None,
        symbols: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(self.path)

        panel = canonicalize_panel(self._read())
        assert_panel_schema(panel)
        filtered = _filter_panel(panel, start_date=start_date, end_date=end_date, symbols=symbols)
        filtered = canonicalize_panel(filtered)
        assert_panel_schema(filtered)
        return filtered

    def _read(self) -> pd.DataFrame:
        raise NotImplementedError


class LocalParquetProvider(_BaseLocalProvider):
    """Load a local Parquet market data panel."""

    def _read(self) -> pd.DataFrame:
        return pd.read_parquet(self.path)


class LocalCSVProvider(_BaseLocalProvider):
    """Load a local CSV market data panel."""

    def _read(self) -> pd.DataFrame:
        return pd.read_csv(self.path, dtype={"symbol": "string"})


def _filter_panel(
    panel: pd.DataFrame,
    start_date: Any | None,
    end_date: Any | None,
    symbols: Iterable[str] | None,
) -> pd.DataFrame:
    result = panel

    if start_date is not None:
        result = result.loc[result["date"] >= pd.to_datetime(start_date)]

    if end_date is not None:
        result = result.loc[result["date"] <= pd.to_datetime(end_date)]

    if symbols is not None:
        symbol_values = [symbols] if isinstance(symbols, str) else list(symbols)
        symbol_set = {str(symbol) for symbol in symbol_values}
        result = result.loc[result["symbol"].astype(str).isin(symbol_set)]

    return result.copy()
