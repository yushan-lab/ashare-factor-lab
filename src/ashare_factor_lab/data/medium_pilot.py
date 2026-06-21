"""Twelve-year medium Baostock pilot download and audit helpers."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

from ashare_factor_lab.data.audit import audit_real_panel
from ashare_factor_lab.data.baostock_pilot import ADJUSTFLAG_MEANING, _download_benchmark, _load_or_download_symbol
from ashare_factor_lab.data.cross_source_v2 import cross_validate_panel_with_akshare
from ashare_factor_lab.data.eligibility import build_daily_eligibility
from ashare_factor_lab.data.historical_universe import build_historical_universe_dataset
from ashare_factor_lab.data.internal_consistency import check_internal_consistency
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

_TITLE_SUFFIX = "Real A-share public data; not an execution-grade vendor feed"


def select_medium_pilot_symbols(snapshots: pd.DataFrame, max_symbols: int = 100) -> list[str]:
    if snapshots.empty or not {"snapshot_date", "symbol"}.issubset(snapshots.columns):
        raise ValueError("empty_historical_universe")
    data = snapshots.copy()
    data["snapshot_date"] = pd.to_datetime(data["snapshot_date"], errors="coerce")
    data["symbol"] = data["symbol"].astype(str).str.zfill(6)
    selected: list[str] = []
    bucket_size = max(1, max_symbols // 4)
    for year in [2014, 2020, 2025]:
        bucket = data.loc[data["snapshot_date"].dt.year.eq(year), "symbol"].drop_duplicates().sort_values()
        selected.extend(bucket.head(bucket_size).tolist())
    selected.extend(_churn_symbols(data, bucket_size))
    selected = _deduplicate(selected)
    if len(selected) < max_symbols:
        selected.extend(
            symbol
            for symbol in data["symbol"].drop_duplicates().sort_values().tolist()
            if symbol not in set(selected)
        )
    return selected[:max_symbols]


def download_baostock_medium_pilot(
    provider: BaostockProvider,
    start_date: str,
    end_date: str,
    max_symbols: int,
    output: Path,
) -> dict[str, Any]:
    raw_output = Path(output)
    processed_output = Path("data") / "processed" / "baostock_medium_pilot"
    historical_output = Path("data") / "raw" / "baostock" / "historical_universe"
    raw_output.mkdir(parents=True, exist_ok=True)
    processed_output.mkdir(parents=True, exist_ok=True)

    snapshots, membership_all = _load_or_build_historical_universe(provider, historical_output, start_date, end_date)
    selected_symbols = select_medium_pilot_symbols(snapshots, max_symbols=max_symbols)
    failures: list[dict[str, Any]] = []
    price_frames: list[pd.DataFrame] = []
    with provider.session():
        for symbol in selected_symbols:
            try:
                panel = _load_or_download_symbol(provider, raw_output, symbol, start_date, end_date)
                price_frames.append(panel)
            except Exception as exc:
                failures.append({"symbol": symbol, "error": str(exc)})
        benchmark, benchmark_endpoint = _download_benchmark(provider, raw_output, start_date, end_date)

    market_panel = (
        pd.concat(price_frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
        if price_frames
        else pd.DataFrame()
    )
    universe_daily = membership_all.loc[membership_all["symbol"].astype(str).str.zfill(6).isin(selected_symbols)].copy()
    universe_daily = universe_daily.sort_values(["date", "symbol"]).reset_index(drop=True)
    eligibility = build_daily_eligibility(market_panel, universe_daily)

    market_panel.to_parquet(processed_output / "market_panel.parquet", index=False)
    universe_daily.to_parquet(processed_output / "universe_daily.parquet", index=False)
    eligibility.to_parquet(processed_output / "eligibility_daily.parquet", index=False)
    benchmark.to_parquet(processed_output / "benchmark.parquet", index=False)
    pd.DataFrame({"symbol": selected_symbols}).to_parquet(raw_output / "selected_symbols.parquet", index=False)
    write_json(raw_output / "failures.json", failures)

    cross = cross_validate_panel_with_akshare(
        market_panel,
        Path("artifacts") / "cross_source_validation_v2",
        seed=42,
        sleep_seconds=2.0,
    )
    consistency = check_internal_consistency(market_panel, Path("artifacts") / "internal_consistency")
    manifest = _medium_manifest(
        provider=provider,
        start_date=start_date,
        end_date=end_date,
        selected_symbols=selected_symbols,
        market_panel=market_panel,
        universe_daily=universe_daily,
        eligibility=eligibility,
        benchmark_endpoint=benchmark_endpoint,
        failures=failures,
        processed_output=processed_output,
        raw_output=raw_output,
        cross_summary=cross["summary"],
        consistency_summary=consistency["summary"],
    )
    write_json(raw_output / "download_manifest.json", manifest)
    write_json(processed_output / "manifest_public.json", public_manifest(manifest))
    return manifest


def write_medium_audit_artifacts(
    input_path: Path,
    universe_path: Path,
    eligibility_path: Path,
    output_dir: Path,
    manifest_path: Path | None = None,
) -> int:
    panel = pd.read_parquet(input_path)
    universe = pd.read_parquet(universe_path)
    eligibility = pd.read_parquet(eligibility_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path and manifest_path.exists() else None
    result = audit_real_panel(panel, universe, output_dir=output_dir, manifest=manifest)

    eligibility_metrics, eligibility_errors = _eligibility_metrics(eligibility)
    result.metrics.update(eligibility_metrics)
    result.errors.extend(eligibility_errors)
    write_json(output_dir / "audit.json", result.to_dict())
    (output_dir / "audit.md").write_text(_medium_audit_md(result.to_dict()), encoding="utf-8")
    if manifest is not None:
        write_json(output_dir / "manifest_public.json", public_manifest(manifest))
    _plot_eligibility_breakdown(eligibility, output_dir / "eligibility_breakdown.png")
    _plot_membership_churn(universe, output_dir / "membership_churn.png")
    _write_medium_bundle(output_dir)
    return len(result.errors)


def _load_or_build_historical_universe(
    provider: BaostockProvider,
    historical_output: Path,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    snapshots_path = historical_output / "snapshots.parquet"
    membership_path = historical_output / "membership_daily.parquet"
    if snapshots_path.exists() and membership_path.exists():
        snapshots = pd.read_parquet(snapshots_path)
        membership = pd.read_parquet(membership_path)
        if not snapshots.empty and not membership.empty:
            return snapshots, membership
    built = build_historical_universe_dataset(provider, start_date=start_date, end_date=end_date, output_dir=historical_output)
    return built["snapshots"], built["membership_daily"]


def _churn_symbols(data: pd.DataFrame, limit: int) -> list[str]:
    dates = sorted(data["snapshot_date"].dropna().unique().tolist())
    if len(dates) < 2:
        return []
    first = set(data.loc[data["snapshot_date"].eq(dates[0]), "symbol"])
    last = set(data.loc[data["snapshot_date"].eq(dates[-1]), "symbol"])
    counts = data.groupby("symbol")["snapshot_date"].nunique()
    total_snapshots = data["snapshot_date"].nunique()
    churn = sorted((set(counts[counts < total_snapshots].index) | (first ^ last)))
    return churn[:limit]


def _deduplicate(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        symbol = str(value).zfill(6)
        if symbol not in seen:
            seen.add(symbol)
            result.append(symbol)
    return result


def _medium_manifest(
    provider: BaostockProvider,
    start_date: str,
    end_date: str,
    selected_symbols: list[str],
    market_panel: pd.DataFrame,
    universe_daily: pd.DataFrame,
    eligibility: pd.DataFrame,
    benchmark_endpoint: str,
    failures: list[dict[str, Any]],
    processed_output: Path,
    raw_output: Path,
    cross_summary: dict[str, Any],
    consistency_summary: dict[str, Any],
) -> dict[str, Any]:
    files = [
        processed_output / "market_panel.parquet",
        processed_output / "universe_daily.parquet",
        processed_output / "eligibility_daily.parquet",
        processed_output / "benchmark.parquet",
    ]
    return {
        "real_data": True,
        "dataset_id": "baostock_medium_pilot_hs300_csi500_union_2014_2025",
        "selected_universe_provider": "baostock_hs300_csi500",
        "selected_price_provider": "baostock",
        "provider_versions": {"baostock": provider.version},
        "requested_start_date": start_date,
        "requested_end_date": end_date,
        "actual_start_date": _date_or_none(market_panel["date"].min()) if not market_panel.empty else None,
        "actual_end_date": _date_or_none(market_panel["date"].max()) if not market_panel.empty else None,
        "requested_symbol_count": len(selected_symbols),
        "successful_symbol_count": int(market_panel["symbol"].nunique()) if not market_panel.empty else 0,
        "failed_symbol_count": len(failures),
        "symbol_count": int(market_panel["symbol"].nunique()) if not market_panel.empty else 0,
        "row_count": int(len(market_panel)),
        "universe_row_count": int(len(universe_daily)),
        "eligible_for_signal_rows": int(eligibility["eligible_for_signal"].sum()) if not eligibility.empty else 0,
        "snapshot_construction_rule": "monthly HS300 and CSI500 union on last trading day, no future backfill",
        "information_lag_rule": "snapshot effective from the next trading day",
        "adjustment_mode": {"raw": "3", "adjusted": "1", "meaning": ADJUSTFLAG_MEANING},
        "benchmark_endpoint": benchmark_endpoint,
        "download_time_utc": retrieved_at_utc(),
        "hashes": hash_files(Path.cwd(), files),
        "content_sha256": sha256_file(processed_output / "market_panel.parquet") if (processed_output / "market_panel.parquet").exists() else "",
        "failed_symbols": failures,
        "selected_symbols": selected_symbols,
        "cross_source_validation_summary": cross_summary,
        "internal_consistency_summary": consistency_summary,
        "git_commit": current_git_commit(),
        "raw_output": raw_output.as_posix(),
        "processed_output": processed_output.as_posix(),
    }


def _eligibility_metrics(eligibility: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    errors: list[dict[str, Any]] = []
    if eligibility.empty:
        return {
            "eligibility_rows": 0,
            "eligible_for_signal_rows": 0,
            "can_buy_base_rows": 0,
            "can_sell_base_rows": 0,
            "st_rows": 0,
            "suspension_rows": 0,
            "eligible_nonmember_rows": 0,
        }, errors
    eligible_nonmember = int((eligibility["eligible_for_signal"].astype(bool) & ~eligibility["is_member"].astype(bool)).sum())
    if eligible_nonmember:
        errors.append(
            {
                "code": "eligible_for_signal_nonmember",
                "message": "eligible_for_signal=True rows must be universe members",
                "row_count": eligible_nonmember,
            }
        )
    metrics = {
        "eligibility_rows": int(len(eligibility)),
        "eligible_for_signal_rows": int(eligibility["eligible_for_signal"].astype(bool).sum()),
        "can_buy_base_rows": int(eligibility["can_buy_base"].astype(bool).sum()),
        "can_sell_base_rows": int(eligibility["can_sell_base"].astype(bool).sum()),
        "st_rows": int(eligibility["is_st"].astype(bool).sum()),
        "suspension_rows": int((~eligibility["is_market_open_for_symbol"].astype(bool)).sum()),
        "eligible_nonmember_rows": eligible_nonmember,
    }
    return metrics, errors


def _medium_audit_md(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    return "\n".join(
        [
            "# Real Data Medium Pilot Audit",
            "",
            _TITLE_SUFFIX,
            "",
            f"- Rows: {metrics.get('total_rows')}",
            f"- Symbols: {metrics.get('symbol_count')}",
            f"- Date range: {metrics.get('start_date')} to {metrics.get('end_date')}",
            f"- Duplicate date-symbol rows: {metrics.get('duplicate_date_symbol')}",
            f"- Eligible-for-signal rows: {metrics.get('eligible_for_signal_rows')}",
            f"- Can-buy-base rows: {metrics.get('can_buy_base_rows')}",
            f"- Can-sell-base rows: {metrics.get('can_sell_base_rows')}",
            f"- Errors: {result['error_count']}",
            f"- Warnings: {result['warning_count']}",
            "",
            "## Errors",
            json.dumps(result["errors"], indent=2, ensure_ascii=False),
            "",
            "## Warnings",
            json.dumps(result["warnings"], indent=2, ensure_ascii=False),
            "",
        ]
    )


def _plot_eligibility_breakdown(eligibility: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = pd.Series(dtype=int)
    if not eligibility.empty:
        counts = pd.Series(
            {
                "eligible_for_signal": int(eligibility["eligible_for_signal"].astype(bool).sum()),
                "can_buy_base": int(eligibility["can_buy_base"].astype(bool).sum()),
                "can_sell_base": int(eligibility["can_sell_base"].astype(bool).sum()),
                "not_market_open": int((~eligibility["is_market_open_for_symbol"].astype(bool)).sum()),
                "st": int(eligibility["is_st"].astype(bool).sum()),
            }
        )
    plt.figure(figsize=(9, 5))
    if not counts.empty:
        counts.plot(kind="bar")
    plt.title(f"Eligibility breakdown - {_TITLE_SUFFIX}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_membership_churn(universe: pd.DataFrame, path: Path) -> None:
    frame = universe.copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    if {"source_snapshot_date", "symbol"}.issubset(frame.columns) and not frame.empty:
        frame["source_snapshot_date"] = pd.to_datetime(frame["source_snapshot_date"], errors="coerce")
        snapshot_symbols = {
            date: set(group["symbol"].astype(str).tolist())
            for date, group in frame.drop_duplicates(["source_snapshot_date", "symbol"]).groupby("source_snapshot_date")
        }
        rows = []
        previous: set[str] | None = None
        for date, symbols in sorted(snapshot_symbols.items()):
            if previous is not None:
                rows.append({"date": date, "changed": len(symbols ^ previous)})
            previous = symbols
        if rows:
            pd.DataFrame(rows).set_index("date")["changed"].plot()
    plt.title(f"Membership churn - {_TITLE_SUFFIX}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _write_medium_bundle(output_dir: Path) -> None:
    bundle = output_dir / "real_data_medium_pilot_bundle.zip"
    names = [
        "audit.json",
        "audit.md",
        "manifest_public.json",
        "coverage_by_date.png",
        "universe_size.png",
        "missingness_by_symbol.png",
        "eligibility_breakdown.png",
        "membership_churn.png",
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
