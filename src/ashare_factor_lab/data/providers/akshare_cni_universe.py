"""CNI universe provider backed by AKShare."""

from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.akshare_mapping import normalize_cni_index_snapshots
from ashare_factor_lab.data.providers.akshare_provider import AkshareProvider
from ashare_factor_lab.data.providers.universe_base import UniverseProvider


class AkshareCNIUniverseProvider(UniverseProvider):
    def __init__(self, index_code: str, provider: AkshareProvider | None = None) -> None:
        self.index_code = index_code
        self.provider = provider or AkshareProvider()

    def load_snapshots(self, start_date: str, end_date: str) -> pd.DataFrame:
        raw = self.provider.universe_hist(self.index_code)
        normalized = normalize_cni_index_snapshots(raw)
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        filtered = normalized.loc[
            (normalized["snapshot_date"] >= start) & (normalized["snapshot_date"] <= end)
        ].copy()
        result = pd.DataFrame()
        result["snapshot_date"] = filtered["snapshot_date"]
        result["symbol"] = filtered["symbol"]
        result["name"] = filtered["name"]
        result["universe"] = self.index_code
        result["industry"] = filtered["industry"]
        result["weight"] = filtered["index_weight"]
        result["source"] = "akshare_cni"
        return result.reset_index(drop=True)
