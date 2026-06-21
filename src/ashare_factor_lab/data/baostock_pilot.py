"""Baostock source probing, mini-pilot download, and validation artifacts."""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from ashare_factor_lab.data.audit import audit_real_panel
from ashare_factor_lab.data.baostock_mapping import (
    baostock_code_to_symbol,
    merge_baostock_raw_adjusted,
    normalize_baostock_nontrading_amounts,
    normalize_baostock_history,
    symbol_to_baostock_code,
)
from ashare_factor_lab.data.baostock_universe import (
    build_baostock_union_snapshots,
    expand_baostock_membership,
    month_end_trading_dates,
)
from ashare_factor_lab.data.manifest import (
    current_git_commit,
    hash_files,
    public_manifest,
    retrieved_at_utc,
    sha256_file,
    write_json,
)
from ashare_factor_lab.data.providers.baostock_provider import BaostockProvider

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ADJUSTFLAG_MEANING = {
    "1": "post-adjusted (hou-fu-quan / hfq)",
    "2": "pre-adjusted (qian-fu-quan / qfq)",
    "3": "unadjusted",
}


def probe_baostock_sources(
    provider: BaostockProvider,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    try:
        with provider.session():
            trade_dates = provider.trade_dates("20230101", end_date)
            month_ends = month_end_trading_dates(trade_dates)
            has_2023_01 = _probe_month(provider, month_ends, "2023-01")
            has_2025_12 = _probe_month(provider, month_ends, "2025-12")
            sample_price = provider.history("sh.600000", start_date, end_date, adjustflag="3")
            has_sample_price = not sample_price.empty
        return {
            "baostock_usable": bool(has_2023_01 and has_2025_12 and has_sample_price),
            "provider_version": provider.version,
            "adjustflag_meaning": ADJUSTFLAG_MEANING,
            "has_2023_01_universe": bool(has_2023_01),
            "has_2025_12_universe": bool(has_2025_12),
            "has_sample_price": bool(has_sample_price),
            "error": None,
        }
    except Exception as exc:
        return {
            "baostock_usable": False,
            "provider_version": provider.version,
            "adjustflag_meaning": ADJUSTFLAG_MEANING,
            "has_2023_01_universe": False,
            "has_2025_12_universe": False,
            "has_sample_price": False,
            "error": str(exc),
        }


def download_baostock_mini_pilot(
    provider: BaostockProvider,
    start_date: str,
    end_date: str,
    max_symbols: int,
    output: Path,
) -> dict[str, Any]:
    raw_output = Path(output)
    processed_output = Path("data") / "processed" / "baostock_mini_pilot"
    raw_output.mkdir(parents=True, exist_ok=True)
    processed_output.mkdir(parents=True, exist_ok=True)

    failures: list[dict[str, Any]] = []
    with provider.session():
        trade_dates = provider.trade_dates("20231201", end_date)
        calendar = pd.DatetimeIndex(
            pd.to_datetime(
                trade_dates.loc[trade_dates["is_trading_day"].astype(str).eq("1"), "calendar_date"],
                errors="coerce",
            ).dropna()
        )
        month_ends = month_end_trading_dates(trade_dates)
        snapshots, universe_warnings = build_baostock_union_snapshots(
            month_ends,
            provider.hs300_stocks,
            provider.zz500_stocks,
            provider.stock_industry,
        )
        seed_snapshot_date = _latest_snapshot_on_or_before(snapshots, "20231231")
        if seed_snapshot_date is None:
            raise ValueError("no_2023_12_snapshot_for_mini_pilot")
        selected_symbols = (
            snapshots.loc[snapshots["snapshot_date"].eq(seed_snapshot_date), "symbol"]
            .drop_duplicates()
            .sort_values()
            .head(max_symbols)
            .tolist()
        )
        if not selected_symbols:
            raise ValueError("empty_mini_pilot_symbol_selection")

        snapshots = snapshots.loc[snapshots["symbol"].isin(selected_symbols)].copy()
        universe_daily, membership_warnings = expand_baostock_membership(
            snapshots,
            calendar,
            start_date=start_date,
            end_date=end_date,
        )

        price_frames: list[pd.DataFrame] = []
        for symbol in selected_symbols:
            try:
                panel = _load_or_download_symbol(provider, raw_output, symbol, start_date, end_date)
                price_frames.append(panel)
            except Exception as exc:
                failures.append({"symbol": symbol, "error": str(exc)})

        benchmark, benchmark_endpoint = _download_benchmark(provider, raw_output, start_date, end_date)

    if price_frames:
        market_panel = pd.concat(price_frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    else:
        market_panel = pd.DataFrame()

    snapshots.to_parquet(raw_output / "universe_snapshots.parquet", index=False)
    universe_daily.to_parquet(processed_output / "universe_daily.parquet", index=False)
    market_panel.to_parquet(processed_output / "market_panel.parquet", index=False)
    benchmark.to_parquet(processed_output / "benchmark.parquet", index=False)

    cross = cross_validate_with_akshare(market_panel, seed=42)
    probe_dir = Path("artifacts") / "provider_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    cross_frame = cross.pop("records")
    cross_frame.to_parquet(probe_dir / "cross_source_validation.parquet", index=False)
    write_json(probe_dir / "cross_source_validation.json", cross)

    manifest = _mini_manifest(
        provider=provider,
        start_date=start_date,
        end_date=end_date,
        selected_symbols=selected_symbols,
        market_panel=market_panel,
        universe_daily=universe_daily,
        benchmark_endpoint=benchmark_endpoint,
        failures=failures,
        warnings=universe_warnings + membership_warnings,
        cross_summary=cross,
        processed_output=processed_output,
        raw_output=raw_output,
    )
    write_json(raw_output / "download_manifest.json", manifest)
    write_json(processed_output / "manifest_public.json", public_manifest(manifest))
    return manifest


def cross_validate_with_akshare(panel: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    if panel.empty:
        return {
            "record_count": 0,
            "symbol_count": 0,
            "close_match_rate": 0.0,
            "volume_match_rate": 0.0,
            "amount_relative_error_median": None,
            "mismatch_examples": [],
            "records": pd.DataFrame(),
            "error": "empty_panel",
        }
    try:
        import akshare as ak  # noqa: PLC0415
    except Exception as exc:
        return {
            "record_count": 0,
            "symbol_count": 0,
            "close_match_rate": 0.0,
            "volume_match_rate": 0.0,
            "amount_relative_error_median": None,
            "mismatch_examples": [],
            "records": pd.DataFrame(),
            "error": str(exc),
        }

    symbols = sorted(panel["symbol"].drop_duplicates().tolist())
    rng = np.random.default_rng(seed)
    chosen = list(rng.choice(symbols, size=min(5, len(symbols)), replace=False))
    records: list[pd.DataFrame] = []
    endpoint_errors: list[dict[str, str]] = []
    for symbol in chosen:
        local = panel.loc[panel["symbol"].eq(symbol)].copy()
        if local.empty:
            continue
        sample_dates = local["date"].drop_duplicates().sort_values()
        sample_dates = sample_dates.iloc[: min(10, len(sample_dates))]
        remote, remote_error = _akshare_stock_hist_with_retries(
            ak,
            symbol=symbol,
            start_date=sample_dates.min().strftime("%Y%m%d"),
            end_date=sample_dates.max().strftime("%Y%m%d"),
        )
        if remote is None or remote.empty:
            endpoint_errors.append({"symbol": symbol, "error": remote_error or "empty_akshare_result"})
            continue
        date_col = _akshare_column(remote, ["date"], fallback_index=0)
        close_col = _akshare_column(remote, ["close"], fallback_index=3)
        volume_col = _akshare_column(remote, ["volume"], fallback_index=6)
        amount_col = _akshare_column(remote, ["amount"], fallback_index=7)
        mapped = pd.DataFrame(
            {
                "date": pd.to_datetime(remote[date_col], errors="coerce"),
                "symbol": symbol,
                "ak_close": pd.to_numeric(remote[close_col], errors="coerce"),
                "ak_volume": pd.to_numeric(remote[volume_col], errors="coerce") * 100,
                "ak_amount": pd.to_numeric(remote[amount_col], errors="coerce"),
            }
        )
        comparison = local.merge(mapped, on=["date", "symbol"], how="inner")
        comparison = comparison.loc[comparison["date"].isin(sample_dates)].copy()
        if comparison.empty:
            continue
        comparison["close_match"] = np.isclose(comparison["close"], comparison["ak_close"], atol=1e-3)
        comparison["volume_match"] = comparison["volume"].round().eq(comparison["ak_volume"].round())
        comparison["amount_relative_error"] = (
            (comparison["amount"] - comparison["ak_amount"]).abs() / comparison["ak_amount"].replace(0, np.nan)
        )
        records.append(
            comparison.loc[
                :,
                [
                    "date",
                    "symbol",
                    "close",
                    "ak_close",
                    "volume",
                    "ak_volume",
                    "amount",
                    "ak_amount",
                    "close_match",
                    "volume_match",
                    "amount_relative_error",
                ],
            ]
        )
    frame = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    if frame.empty:
        return {
            "record_count": 0,
            "symbol_count": 0,
            "close_match_rate": 0.0,
            "volume_match_rate": 0.0,
            "amount_relative_error_median": None,
            "mismatch_examples": [],
            "records": frame,
            "endpoint_errors": endpoint_errors,
            "error": "no_common_records",
        }
    mismatches = frame.loc[~(frame["close_match"] & frame["volume_match"])].head(10)
    return {
        "record_count": int(len(frame)),
        "symbol_count": int(frame["symbol"].nunique()),
        "close_match_rate": float(frame["close_match"].mean()),
        "volume_match_rate": float(frame["volume_match"].mean()),
        "amount_relative_error_median": float(frame["amount_relative_error"].median()),
        "mismatch_examples": json.loads(mismatches.to_json(orient="records", date_format="iso")),
        "endpoint_errors": endpoint_errors,
        "records": frame,
        "error": None,
    }


def _akshare_stock_hist_with_retries(
    ak: Any,
    symbol: str,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame | None, str | None]:
    last_error: str | None = None
    for attempt in range(3):
        try:
            return ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="",
            ), None
        except Exception as exc:
            last_error = str(exc)
            time.sleep(0.5 * (2**attempt))
    return None, last_error


def _akshare_column(df: pd.DataFrame, tokens: list[str], fallback_index: int) -> str:
    normalized = {str(column).strip().replace(" ", "").lower(): column for column in df.columns}
    alias_map = {
        "date": ["date", "\u65e5\u671f"],
        "close": ["close", "\u6536\u76d8"],
        "volume": ["volume", "\u6210\u4ea4\u91cf"],
        "amount": ["amount", "\u6210\u4ea4\u989d"],
    }
    for token in tokens:
        for alias in alias_map.get(token, [token]):
            key = alias.strip().replace(" ", "").lower()
            if key in normalized:
                return normalized[key]
    return str(df.columns[fallback_index])


def write_mini_audit_artifacts(
    input_path: Path,
    universe_path: Path,
    output_dir: Path,
    manifest_path: Path | None = None,
) -> int:
    panel = pd.read_parquet(input_path)
    universe = pd.read_parquet(universe_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path and manifest_path.exists() else None
    result = audit_real_panel(panel, universe, output_dir=output_dir, manifest=manifest)
    _plot_cross_source(output_dir)
    _write_mini_bundle(output_dir)
    return len(result.errors)


def _load_or_download_symbol(
    provider: BaostockProvider,
    raw_output: Path,
    symbol: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    path = raw_output / "prices" / f"{symbol}.parquet"
    if path.exists():
        try:
            existing = pd.read_parquet(path)
            if not existing.empty:
                repaired = normalize_baostock_nontrading_amounts(existing)
                if not repaired.equals(existing):
                    tmp = path.with_suffix(".tmp.parquet")
                    repaired.to_parquet(tmp, index=False)
                    os.replace(tmp, path)
                return repaired
        except Exception:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    code = symbol_to_baostock_code(symbol)
    raw = normalize_baostock_history(provider.history(code, start_date, end_date, adjustflag="3"), adjusted=False)
    adjusted = normalize_baostock_history(provider.history(code, start_date, end_date, adjustflag="1"), adjusted=True)
    panel = merge_baostock_raw_adjusted(raw, adjusted)
    tmp = path.with_suffix(".tmp.parquet")
    panel.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return panel


def _download_benchmark(
    provider: BaostockProvider,
    raw_output: Path,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, str]:
    for code in ("sh.000906", "sh.000300", "sh.000905"):
        try:
            raw = provider.history(code, start_date, end_date, adjustflag="3")
            panel = normalize_baostock_history(raw, adjusted=False)
            path = raw_output / "benchmark" / f"{code}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            panel.to_parquet(path, index=False)
            return panel, code
        except Exception:
            continue
    raise ValueError("no_baostock_benchmark_available")


def _probe_month(provider: BaostockProvider, month_ends: pd.DatetimeIndex, month: str) -> bool:
    candidates = [date for date in month_ends if pd.Timestamp(date).strftime("%Y-%m") == month]
    if not candidates:
        return False
    date = pd.Timestamp(candidates[-1]).strftime("%Y-%m-%d")
    return not provider.hs300_stocks(date).empty and not provider.zz500_stocks(date).empty


def _latest_snapshot_on_or_before(snapshots: pd.DataFrame, cutoff_date: str) -> pd.Timestamp | None:
    eligible = snapshots.loc[pd.to_datetime(snapshots["snapshot_date"]) <= pd.to_datetime(cutoff_date)]
    if eligible.empty:
        return None
    return pd.Timestamp(eligible["snapshot_date"].max())


def _mini_manifest(
    provider: BaostockProvider,
    start_date: str,
    end_date: str,
    selected_symbols: list[str],
    market_panel: pd.DataFrame,
    universe_daily: pd.DataFrame,
    benchmark_endpoint: str,
    failures: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    cross_summary: dict[str, Any],
    processed_output: Path,
    raw_output: Path,
) -> dict[str, Any]:
    files = [
        processed_output / "market_panel.parquet",
        processed_output / "universe_daily.parquet",
        processed_output / "benchmark.parquet",
    ]
    return {
        "real_data": True,
        "selected_universe_provider": "baostock_hs300_csi500",
        "selected_price_provider": "baostock",
        "provider_versions": {"baostock": provider.version},
        "requested_start_date": start_date,
        "requested_end_date": end_date,
        "actual_start_date": _date_or_none(market_panel["date"].min()) if not market_panel.empty else None,
        "actual_end_date": _date_or_none(market_panel["date"].max()) if not market_panel.empty else None,
        "symbol_count": int(market_panel["symbol"].nunique()) if not market_panel.empty else 0,
        "requested_symbol_count": len(selected_symbols),
        "successful_symbol_count": int(market_panel["symbol"].nunique()) if not market_panel.empty else 0,
        "failed_symbol_count": len(failures),
        "row_count": int(len(market_panel)),
        "snapshot_construction_rule": "monthly HS300 and CSI500 union on last trading day",
        "information_lag_rule": "month-end snapshot effective from next trading day",
        "adjustment_mode": {"raw": "3", "adjusted": "1", "meaning": ADJUSTFLAG_MEANING},
        "benchmark_endpoint": benchmark_endpoint,
        "download_time_utc": retrieved_at_utc(),
        "hashes": hash_files(Path.cwd(), files),
        "content_sha256": sha256_file(processed_output / "market_panel.parquet") if (processed_output / "market_panel.parquet").exists() else "",
        "failed_symbols": failures,
        "warnings": warnings,
        "cross_source_validation_summary": {key: value for key, value in cross_summary.items() if key != "records"},
        "git_commit": current_git_commit(),
        "raw_output": raw_output.as_posix(),
        "processed_output": processed_output.as_posix(),
    }


def _plot_cross_source(output_dir: Path) -> None:
    path = Path("artifacts") / "provider_probe" / "cross_source_validation.parquet"
    output_path = output_dir / "cross_source_difference.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 4))
    if path.exists():
        frame = pd.read_parquet(path)
        if not frame.empty and "amount_relative_error" in frame.columns:
            frame["amount_relative_error"].plot(kind="hist", bins=30)
    plt.title("Cross-source difference; Real A-share public data; not an execution-grade vendor feed")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _write_mini_bundle(output_dir: Path) -> None:
    bundle = output_dir / "real_data_mini_pilot_bundle.zip"
    names = [
        "audit.json",
        "audit.md",
        "manifest_public.json",
        "coverage_by_date.png",
        "universe_size.png",
        "missingness_by_symbol.png",
        "cross_source_difference.png",
    ]
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            path = output_dir / name
            if path.exists():
                archive.write(path, arcname=name)


def _date_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")
