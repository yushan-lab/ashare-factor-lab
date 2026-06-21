from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ashare_factor_lab.data.downloader import DownloadConfig, RealDataDownloader


@dataclass
class FakeAkshareProvider:
    fail_once: set[str] = field(default_factory=set)
    empty_symbols: set[str] = field(default_factory=set)
    raw_calls: list[str] = field(default_factory=list)
    hfq_calls: list[str] = field(default_factory=list)

    def stock_hist(self, symbol: str, start_date: str, end_date: str, adjust: str) -> pd.DataFrame:
        if adjust == "":
            self.raw_calls.append(symbol)
        else:
            self.hfq_calls.append(symbol)

        if symbol in self.fail_once:
            self.fail_once.remove(symbol)
            raise RuntimeError("temporary failure")
        if symbol in self.empty_symbols:
            return pd.DataFrame()

        return pd.DataFrame(
            {
                "日期": ["2023-01-03", "2023-01-04"],
                "股票代码": [symbol, symbol],
                "开盘": [10.0, 10.1] if adjust == "" else [20.0, 20.2],
                "最高": [10.5, 10.6] if adjust == "" else [21.0, 21.2],
                "最低": [9.8, 9.9] if adjust == "" else [19.6, 19.8],
                "收盘": [10.2, 10.3] if adjust == "" else [20.4, 20.6],
                "成交量": [12, 13],
                "成交额": [12240.0, 13390.0],
                "换手率": [3.5, 3.6],
            }
        )


def make_config(tmp_path: Path, refresh: bool = False) -> DownloadConfig:
    return DownloadConfig(
        index_code="399311",
        start_date="20230101",
        end_date="20230110",
        output=tmp_path,
        sleep_seconds=0.0,
        max_retries=1,
        refresh=refresh,
    )


def test_completed_symbol_file_is_not_downloaded_again(tmp_path: Path) -> None:
    provider = FakeAkshareProvider()
    downloader = RealDataDownloader(provider, make_config(tmp_path))

    first = downloader.download_symbol("000001")
    second = downloader.download_symbol("000001")

    assert first.success is True
    assert second.skipped is True
    assert provider.raw_calls == ["000001"]
    assert provider.hfq_calls == ["000001"]


def test_corrupt_parquet_triggers_redownload(tmp_path: Path) -> None:
    provider = FakeAkshareProvider()
    price_path = tmp_path / "prices" / "000001.parquet"
    price_path.parent.mkdir(parents=True)
    price_path.write_bytes(b"not parquet")

    result = RealDataDownloader(provider, make_config(tmp_path)).download_symbol("000001")

    assert result.success is True
    assert provider.raw_calls == ["000001"]


def test_empty_interface_result_is_failure(tmp_path: Path) -> None:
    provider = FakeAkshareProvider(empty_symbols={"000001"})
    downloader = RealDataDownloader(provider, make_config(tmp_path))

    result = downloader.download_symbol("000001")

    assert result.success is False
    assert "empty" in result.error_message.lower()
    assert (tmp_path / "manifests" / "failures.json").exists()


def test_download_can_resume_after_symbol_failure(tmp_path: Path) -> None:
    provider = FakeAkshareProvider(fail_once={"000002"})
    downloader = RealDataDownloader(provider, make_config(tmp_path))

    first_results = downloader.download_symbols(["000001", "000002"])
    second_results = downloader.download_symbols(["000001", "000002"])

    assert [result.success for result in first_results] == [True, False]
    assert [result.skipped for result in second_results] == [True, False]
    assert [result.success for result in second_results] == [True, True]
    assert provider.raw_calls.count("000001") == 1
    assert provider.raw_calls.count("000002") == 2
