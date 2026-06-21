"""Resumable AKShare real-data downloader."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_factor_lab.data.akshare_mapping import (
    MARKET_PANEL_COLUMNS,
    merge_raw_and_hfq_prices,
    normalize_benchmark_index,
    normalize_cni_index_snapshots,
    normalize_stock_hist_raw,
)
from ashare_factor_lab.data.manifest import (
    current_git_commit,
    hash_files,
    public_manifest,
    retrieved_at_utc,
    sha256_file,
    write_json,
)
from ashare_factor_lab.data.schema import assert_panel_schema, canonicalize_panel
from ashare_factor_lab.data.universe import expand_membership, select_pilot_symbols


@dataclass(frozen=True)
class DownloadConfig:
    index_code: str
    start_date: str
    end_date: str
    output: Path
    mode: str = "pilot"
    max_symbols: int | None = 50
    sleep_seconds: float = 0.2
    max_retries: int = 5
    refresh: bool = False
    processed_output: Path | None = None


@dataclass(frozen=True)
class SymbolDownloadResult:
    symbol: str
    success: bool
    skipped: bool
    path: Path
    row_count: int = 0
    error_message: str = ""
    raw_hfq_date_mismatch_count: int = 0


def download_real_dataset(provider: Any, config: DownloadConfig) -> dict[str, Any]:
    """Download universe, benchmark, stock prices, processed panels, and manifest."""

    downloader = RealDataDownloader(provider, config)
    downloader.ensure_directories()

    snapshots_raw = _call_with_retries(
        label="universe:index_detail_hist_cni",
        fn=lambda: provider.universe_hist(config.index_code),
        config=config,
    )
    snapshots = normalize_cni_index_snapshots(snapshots_raw)
    universe_path = downloader.universe_dir / "universe_snapshots.parquet"
    _atomic_write_parquet(snapshots, universe_path)

    benchmark_result = _call_with_retries(
        label="benchmark",
        fn=lambda: provider.benchmark(config.index_code, config.start_date, config.end_date),
        config=config,
    )
    benchmark = normalize_benchmark_index(benchmark_result.data, symbol=config.index_code)
    start = pd.to_datetime(config.start_date)
    end = pd.to_datetime(config.end_date)
    benchmark = benchmark.loc[(benchmark["date"] >= start) & (benchmark["date"] <= end)].reset_index(drop=True)
    if benchmark.empty:
        raise ValueError("empty_benchmark_after_date_filter")

    benchmark_path = downloader.benchmark_dir / f"benchmark_{config.index_code}.parquet"
    _atomic_write_parquet(benchmark, benchmark_path)

    symbols = _select_symbols(config, snapshots)
    results = downloader.download_symbols(symbols)

    price_frames = []
    for symbol in symbols:
        path = downloader.price_path(symbol)
        if downloader.is_complete_price_file(path):
            price_frames.append(pd.read_parquet(path))

    if price_frames:
        market_panel = canonicalize_panel(pd.concat(price_frames, ignore_index=True))
        assert_panel_schema(market_panel)
    else:
        market_panel = pd.DataFrame(columns=MARKET_PANEL_COLUMNS)

    trading_calendar = pd.DatetimeIndex(benchmark["date"].sort_values().drop_duplicates())
    membership = expand_membership(
        snapshots.loc[snapshots["symbol"].isin(symbols)].copy(),
        trading_calendar=trading_calendar,
        start_date=config.start_date,
        end_date=config.end_date,
    )

    processed_dir = config.processed_output or _default_processed_dir(config.mode)
    processed_dir.mkdir(parents=True, exist_ok=True)
    market_path = processed_dir / "market_panel.parquet"
    universe_daily_path = processed_dir / "universe_daily.parquet"
    benchmark_processed_path = processed_dir / "benchmark.parquet"
    _atomic_write_parquet(market_panel, market_path)
    _atomic_write_parquet(membership, universe_daily_path)
    _atomic_write_parquet(benchmark, benchmark_processed_path)

    successful = [result for result in results if result.success]
    failed = [result for result in results if not result.success]
    all_files = [
        universe_path,
        benchmark_path,
        market_path,
        universe_daily_path,
        benchmark_processed_path,
        *[downloader.price_path(symbol) for symbol in symbols if downloader.price_path(symbol).exists()],
    ]
    file_hashes = hash_files(Path.cwd(), [path.resolve() for path in all_files if path.exists()])
    content_hash = sha256_file(market_path) if market_path.exists() else ""
    manifest = {
        "dataset_id": f"guozheng1000_{config.mode}_akshare",
        "real_data": True,
        "provider": "akshare",
        "akshare_version": str(getattr(provider, "version", "unknown")),
        "index_code": config.index_code,
        "index_name": "国证1000",
        "requested_start_date": config.start_date,
        "requested_end_date": config.end_date,
        "retrieved_at_utc": retrieved_at_utc(),
        "universe_endpoint": "index_detail_hist_cni",
        "benchmark_endpoint": benchmark_result.endpoint,
        "price_endpoint": "stock_zh_a_hist",
        "adjustment_modes": ["", "hfq"],
        "requested_symbol_count": len(symbols),
        "successful_symbol_count": len(successful),
        "failed_symbol_count": len(failed),
        "raw_row_count": int(sum(result.row_count for result in successful)),
        "processed_row_count": int(len(market_panel)),
        "first_data_date": _date_string(market_panel["date"].min()) if not market_panel.empty else None,
        "last_data_date": _date_string(market_panel["date"].max()) if not market_panel.empty else None,
        "volume_unit": "share",
        "amount_unit": "CNY",
        "turnover_rate_unit": "decimal",
        "content_sha256": content_hash,
        "file_hashes": file_hashes,
        "git_commit": current_git_commit(),
        "symbols": symbols,
        "failed_symbols": [result.symbol for result in failed],
        "raw_hfq_date_mismatch_count": int(
            sum(result.raw_hfq_date_mismatch_count for result in successful)
        ),
    }

    manifest_path = downloader.manifest_dir / "download_manifest.json"
    write_json(manifest_path, manifest)
    write_json(downloader.manifest_dir / "manifest_public.json", public_manifest(manifest))
    return manifest


class RealDataDownloader:
    """Single-threaded, resumable stock-price downloader."""

    def __init__(self, provider: Any, config: DownloadConfig) -> None:
        self.provider = provider
        self.config = config
        self.output = Path(config.output)

    @property
    def universe_dir(self) -> Path:
        return self.output / "universe"

    @property
    def benchmark_dir(self) -> Path:
        return self.output / "benchmark"

    @property
    def prices_dir(self) -> Path:
        return self.output / "prices"

    @property
    def manifest_dir(self) -> Path:
        return self.output / "manifests"

    def ensure_directories(self) -> None:
        for directory in (self.universe_dir, self.benchmark_dir, self.prices_dir, self.manifest_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def price_path(self, symbol: str) -> Path:
        return self.prices_dir / f"{symbol}.parquet"

    def download_symbols(self, symbols: list[str]) -> list[SymbolDownloadResult]:
        return [self.download_symbol(symbol) for symbol in symbols]

    def download_symbol(self, symbol: str) -> SymbolDownloadResult:
        self.ensure_directories()
        path = self.price_path(symbol)
        if not self.config.refresh and self.is_complete_price_file(path):
            rows = len(pd.read_parquet(path))
            return SymbolDownloadResult(symbol=symbol, success=True, skipped=True, path=path, row_count=rows)

        last_error = ""
        attempts = max(1, min(self.config.max_retries, 5))
        for attempt in range(attempts):
            try:
                result = self._download_symbol_once(symbol=symbol, path=path)
                return result
            except Exception as exc:
                last_error = str(exc)
                self._record_failure(symbol=symbol, error=last_error, attempt=attempt + 1)
                if attempt + 1 < attempts:
                    time.sleep(self.config.sleep_seconds * (2**attempt))

        return SymbolDownloadResult(
            symbol=symbol,
            success=False,
            skipped=False,
            path=path,
            error_message=last_error,
        )

    def is_complete_price_file(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            panel = pd.read_parquet(path)
            if panel.empty:
                return False
            missing = [column for column in MARKET_PANEL_COLUMNS if column not in panel.columns]
            if missing:
                return False
            assert_panel_schema(canonicalize_panel(panel))
        except Exception:
            return False
        return True

    def _download_symbol_once(self, symbol: str, path: Path) -> SymbolDownloadResult:
        raw = self._stock_hist(symbol=symbol, adjust="")
        if raw.empty:
            raise ValueError(f"empty raw result for {symbol}")
        raw_panel = normalize_stock_hist_raw(raw, symbol=symbol)

        hfq = self._stock_hist(symbol=symbol, adjust="hfq")
        if hfq.empty:
            raise ValueError(f"empty hfq result for {symbol}")
        panel, diagnostics = merge_raw_and_hfq_prices(raw_panel, hfq, symbol=symbol)
        if panel.empty:
            raise ValueError(f"empty merged result for {symbol}")

        _atomic_write_parquet(panel, path)
        return SymbolDownloadResult(
            symbol=symbol,
            success=True,
            skipped=False,
            path=path,
            row_count=len(panel),
            raw_hfq_date_mismatch_count=diagnostics["raw_hfq_date_mismatch_count"],
        )

    def _stock_hist(self, symbol: str, adjust: str) -> pd.DataFrame:
        data = self.provider.stock_hist(
            symbol=symbol,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            adjust=adjust,
        )
        if self.config.sleep_seconds > 0:
            time.sleep(self.config.sleep_seconds)
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"AKShare stock_hist returned {type(data)!r}, expected DataFrame")
        return data

    def _record_failure(self, symbol: str, error: str, attempt: int) -> None:
        path = self.manifest_dir / "failures.json"
        existing: list[dict[str, Any]]
        if path.exists():
            try:
                existing = list(pd.read_json(path).to_dict(orient="records"))
            except Exception:
                existing = []
        else:
            existing = []

        existing.append(
            {
                "symbol": symbol,
                "attempt": attempt,
                "error": error,
                "recorded_at_utc": retrieved_at_utc(),
            }
        )
        write_json(path, existing)


def _select_symbols(config: DownloadConfig, snapshots: pd.DataFrame) -> list[str]:
    if config.mode == "pilot":
        limit = config.max_symbols or 50
        return select_pilot_symbols(snapshots, as_of_date=config.end_date, max_symbols=limit)
    if config.mode == "full":
        end = pd.to_datetime(config.end_date)
        eligible = snapshots.loc[pd.to_datetime(snapshots["snapshot_date"]) <= end]
        return sorted(eligible["symbol"].dropna().astype(str).unique().tolist())
    raise ValueError(f"unsupported mode: {config.mode}")


def _call_with_retries(label: str, fn: Any, config: DownloadConfig) -> Any:
    attempts = max(1, min(config.max_retries, 5))
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            result = fn()
            if isinstance(result, pd.DataFrame) and result.empty:
                raise ValueError(f"{label} returned empty DataFrame")
            return result
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(config.sleep_seconds * (2**attempt))
    raise RuntimeError(f"{label} failed after {attempts} attempt(s): {last_error}") from last_error


def _default_processed_dir(mode: str) -> Path:
    suffix = "pilot" if mode == "pilot" else "full"
    return Path("data") / "processed" / f"guozheng1000_{suffix}"


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _date_string(value: Any) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")
