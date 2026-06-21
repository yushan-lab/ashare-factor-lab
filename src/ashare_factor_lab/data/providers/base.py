"""Provider interfaces for market data panels."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

import pandas as pd


class MarketDataProvider(ABC):
    """Abstract loader for local or external market data sources."""

    @abstractmethod
    def load(
        self,
        start_date: Any | None = None,
        end_date: Any | None = None,
        symbols: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Load a canonical long-format market data panel."""
