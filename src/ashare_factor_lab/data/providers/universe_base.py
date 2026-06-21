"""Abstract universe provider interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class UniverseProvider(ABC):
    """Provider that returns normalized constituent snapshots."""

    @abstractmethod
    def load_snapshots(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Return snapshot_date/symbol/name/universe/industry/weight/source columns."""
