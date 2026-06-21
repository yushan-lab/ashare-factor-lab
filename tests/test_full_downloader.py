from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ashare_factor_lab.data.full_downloader import FullDownloadConfig, download_baostock_full


def test_full_downloader_resumes_and_skips_completed_symbols(tmp_path) -> None:
    provider = FakeProvider()
    master = _master(["000001", "000002"])
    universe = tmp_path / "universe"
    universe.mkdir()
    master.to_parquet(universe / "universe_symbol_master.parquet", index=False)

    first = download_baostock_full(provider, FullDownloadConfig("20200101", "20200131", universe, tmp_path / "raw", stop_after_symbols=1))
    second = download_baostock_full(provider, FullDownloadConfig("20200101", "20200131", universe, tmp_path / "raw", stop_after_symbols=2))

    assert first["completed_symbol_count"] == 1
    assert second["completed_symbol_count"] == 2
    assert provider.calls.count(("sz.000001", "3")) == 1
    assert provider.calls.count(("sz.000001", "1")) == 1
    assert (tmp_path / "raw" / "manifests" / "progress.json").exists()


def test_corrupt_single_symbol_cache_is_redownloaded(tmp_path) -> None:
    provider = FakeProvider()
    master = _master(["000001"])
    universe = tmp_path / "universe"
    universe.mkdir()
    master.to_parquet(universe / "universe_symbol_master.parquet", index=False)
    raw_path = tmp_path / "raw" / "prices" / "raw" / "000001.parquet"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_text("not parquet", encoding="utf-8")

    result = download_baostock_full(provider, FullDownloadConfig("20200101", "20200131", universe, tmp_path / "raw"))

    assert result["completed_symbol_count"] == 1
    assert provider.calls.count(("sz.000001", "3")) == 1


@dataclass
class FakeSession:
    provider: "FakeProvider"

    def __enter__(self) -> "FakeProvider":
        return self.provider

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None


class FakeProvider:
    version = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def session(self) -> FakeSession:
        return FakeSession(self)

    def history(self, code: str, start_date: str, end_date: str, adjustflag: str) -> pd.DataFrame:
        self.calls.append((code, adjustflag))
        return pd.DataFrame(
            {
                "date": ["2020-01-02"],
                "code": [code],
                "open": ["10"],
                "high": ["11"],
                "low": ["9"],
                "close": ["10.5"],
                "preclose": ["10"],
                "volume": ["100"],
                "amount": ["1000"],
                "adjustflag": [adjustflag],
                "turn": ["1"],
                "tradestatus": ["1"],
                "pctChg": ["5"],
                "peTTM": ["10"],
                "pbMRQ": ["1"],
                "psTTM": ["2"],
                "pcfNcfTTM": ["3"],
                "isST": ["0"],
            }
        )


def _master(symbols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": symbols,
            "exchange": ["sz"] * len(symbols),
            "code_name": symbols,
            "ipo_date": [pd.Timestamp("1990-01-01")] * len(symbols),
            "out_date": [pd.NaT] * len(symbols),
            "selected_for_full_download": [True] * len(symbols),
        }
    )
