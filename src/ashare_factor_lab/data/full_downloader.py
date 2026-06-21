"""Recoverable full Baostock downloader."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_factor_lab.data.baostock_mapping import normalize_baostock_history, symbol_to_baostock_code
from ashare_factor_lab.data.baostock_pilot import _download_benchmark
from ashare_factor_lab.data.full_universe import ensure_full_universe_artifacts
from ashare_factor_lab.data.manifest import retrieved_at_utc, write_json


@dataclass(frozen=True)
class FullDownloadConfig:
    start_date: str
    end_date: str
    universe: Path
    output: Path
    sleep_seconds: float = 0.2
    max_retries: int = 5
    refresh: bool = False
    resume: bool = True
    start_symbol: str | None = None
    stop_after_symbols: int | None = None


def download_baostock_full(provider: Any, config: FullDownloadConfig) -> dict[str, Any]:
    output = Path(config.output)
    manifests = output / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    universe = ensure_full_universe_artifacts(config.universe, config.start_date, config.end_date)
    master = universe["symbol_master"].copy()
    output.mkdir(parents=True, exist_ok=True)
    _write_or_validate_symbol_master(master, output)

    selected = master.loc[master["selected_for_full_download"].astype(bool)].copy()
    selected["symbol"] = selected["symbol"].astype(str).str.zfill(6)
    selected = selected.sort_values("symbol").reset_index(drop=True)
    if config.start_symbol is not None:
        selected = selected.loc[selected["symbol"] >= str(config.start_symbol).zfill(6)].reset_index(drop=True)

    progress = _load_progress(manifests / "progress.json") if config.resume else {}
    completed: set[str] = set(progress.get("completed_symbols", []))
    failures: list[dict[str, Any]] = _load_failures(manifests / "failures.json")
    run_completed = 0
    started_at = retrieved_at_utc()

    try:
        with provider.session():
            for _, row in selected.iterrows():
                symbol = str(row["symbol"]).zfill(6)
                if config.stop_after_symbols is not None and run_completed >= config.stop_after_symbols:
                    break
                raw_path = output / "prices" / "raw" / f"{symbol}.parquet"
                adjusted_path = output / "prices" / "adjusted" / f"{symbol}.parquet"
                if (
                    not config.refresh
                    and symbol in completed
                    and _valid_parquet(raw_path)
                    and _valid_parquet(adjusted_path)
                ):
                    run_completed += 1
                    continue
                try:
                    start, end = _symbol_date_range(row, config.start_date, config.end_date)
                    raw = _download_history(provider, symbol, start, end, "3", config.max_retries)
                    adjusted = _download_history(provider, symbol, start, end, "1", config.max_retries)
                    _atomic_parquet(raw, raw_path)
                    _atomic_parquet(adjusted, adjusted_path)
                    completed.add(symbol)
                except Exception as exc:
                    failures.append({"symbol": symbol, "error": str(exc), "recorded_at_utc": retrieved_at_utc()})
                run_completed += 1
                if run_completed % 25 == 0:
                    _write_progress(manifests / "progress.json", selected, completed, failures, symbol, started_at)
                time.sleep(config.sleep_seconds)
            benchmark_endpoint = _ensure_benchmark(provider, output, config.start_date, config.end_date)
    finally:
        _write_progress(manifests / "progress.json", selected, completed, failures, None, started_at)
        write_json(manifests / "failures.json", failures)

    manifest = {
        "dataset_id": "baostock_hs300_csi500_2014_2025_v1",
        "real_data": True,
        "provider": "baostock",
        "provider_version": getattr(provider, "version", "unknown"),
        "requested_start_date": config.start_date,
        "requested_end_date": config.end_date,
        "symbol_master_count": int(len(master)),
        "attempted_symbol_count": int(len(selected)),
        "completed_symbol_count": int(len(completed)),
        "successful_symbol_count": int(len(completed)),
        "failed_symbol_count": len({item["symbol"] for item in failures}),
        "download_started_at_utc": started_at,
        "download_updated_at_utc": retrieved_at_utc(),
        "benchmark_endpoint": locals().get("benchmark_endpoint"),
        "raw_membership_rows": int(len(universe["membership_raw_daily"])),
        "effective_membership_rows": int(len(universe["membership_effective_daily"])),
        "clipped_before_ipo_rows": int(universe["membership_adjustments"]["adjustment_reason"].eq("before_ipo").sum()),
        "clipped_after_delist_rows": int(universe["membership_adjustments"]["adjustment_reason"].eq("after_delist").sum()),
        "excluded_non_equity_rows": int(universe["membership_adjustments"]["adjustment_reason"].eq("non_equity_security").sum()),
    }
    write_json(manifests / "download_manifest.json", manifest)
    return manifest


def _write_or_validate_symbol_master(master: pd.DataFrame, output: Path) -> None:
    target = output / "universe_symbol_master.parquet"
    if not target.exists():
        master.to_parquet(target, index=False)
        return
    existing = pd.read_parquet(target)
    existing_symbols = set(existing["symbol"].astype(str).str.zfill(6))
    new_symbols = set(master["symbol"].astype(str).str.zfill(6))
    if existing_symbols == new_symbols and len(existing) == len(master):
        return
    diff = {
        "existing_count": len(existing),
        "new_count": len(master),
        "added_symbols": sorted(new_symbols - existing_symbols),
        "removed_symbols": sorted(existing_symbols - new_symbols),
        "message": "symbol master changed; refusing to continue silently",
    }
    write_json(output / "manifests" / "symbol_master_diff.json", diff)
    raise ValueError("symbol_master_changed")


def _ensure_benchmark(provider: Any, output: Path, start_date: str, end_date: str) -> str | None:
    try:
        _, endpoint = _download_benchmark(provider, output, start_date, end_date)
        return endpoint
    except Exception:
        return None


def _download_history(provider: Any, symbol: str, start: str, end: str, adjustflag: str, max_retries: int) -> pd.DataFrame:
    code = symbol_to_baostock_code(symbol)
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            raw = provider.history(code, start, end, adjustflag=adjustflag)
            return normalize_baostock_history(raw, adjusted=adjustflag == "1")
        except Exception as exc:
            last_error = exc
            time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"{symbol} adjustflag={adjustflag} failed after {max_retries} retries: {last_error}")


def _symbol_date_range(row: pd.Series, start_date: str, end_date: str) -> tuple[str, str]:
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    ipo = pd.to_datetime(row.get("ipo_date"), errors="coerce")
    out = pd.to_datetime(row.get("out_date"), errors="coerce")
    if pd.notna(ipo):
        start = max(start, pd.Timestamp(ipo))
    if pd.notna(out):
        end = min(end, pd.Timestamp(out))
    return start.strftime("%Y%m%d"), end.strftime("%Y%m%d")


def _valid_parquet(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        return not pd.read_parquet(path).empty
    except Exception:
        return False


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _load_progress(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_failures(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _write_progress(
    path: Path,
    selected: pd.DataFrame,
    completed: set[str],
    failures: list[dict[str, Any]],
    last_symbol: str | None,
    started_at: str,
) -> None:
    payload = {
        "dataset_id": "baostock_hs300_csi500_2014_2025_v1",
        "started_at_utc": started_at,
        "updated_at_utc": retrieved_at_utc(),
        "requested_symbol_count": int(len(selected)),
        "completed_symbol_count": int(len(completed)),
        "failed_symbol_count": len({item["symbol"] for item in failures}),
        "completed_symbols": sorted(completed),
        "last_symbol": last_symbol,
    }
    write_json(path, payload)
