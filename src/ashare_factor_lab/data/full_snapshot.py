"""Build processed full frozen-snapshot datasets from raw Baostock caches."""

from __future__ import annotations

import json
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_factor_lab.data.baostock_mapping import merge_baostock_raw_adjusted
from ashare_factor_lab.data.eligibility import build_daily_eligibility
from ashare_factor_lab.data.full_universe import ensure_full_universe_artifacts
from ashare_factor_lab.data.manifest import current_git_commit, hash_files, retrieved_at_utc, write_json


DATASET_ID = "baostock_hs300_csi500_2014_2025_v1"


def build_full_snapshot(raw_root: Path, universe_root: Path, output: Path) -> dict[str, Any]:
    raw = Path(raw_root)
    out = Path(output)
    metadata_dir = out / "metadata"
    if (metadata_dir / "FROZEN").exists():
        raise FileExistsError("processed snapshot is frozen; use a new dataset_id for regeneration")
    out.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    universe = ensure_full_universe_artifacts(universe_root, "20140101", "20251231")
    master = pd.read_parquet(raw / "universe_symbol_master.parquet") if (raw / "universe_symbol_master.parquet").exists() else universe["symbol_master"]
    master.to_parquet(metadata_dir / "universe_symbol_master.parquet", index=False)

    row_count = _write_market_partitions(raw, out, master)
    _write_membership_dataset(universe["membership_raw_daily"], out / "membership_raw_daily")
    _write_membership_dataset(universe["membership_effective_daily"], out / "membership_effective_daily")
    universe["membership_adjustments"].to_parquet(metadata_dir / "membership_adjustments.parquet", index=False)
    _write_eligibility_partitions(out, universe["membership_effective_daily"])
    _copy_benchmark(raw / "benchmark", out / "benchmark")

    raw_manifest_path = raw / "manifests" / "download_manifest.json"
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8")) if raw_manifest_path.exists() else {}
    manifest = _build_manifest(out, raw, master, row_count, raw_manifest, universe)
    write_json(metadata_dir / "build_manifest.json", manifest)
    return manifest


def _write_market_partitions(raw_root: Path, output: Path, master: pd.DataFrame) -> int:
    total_rows = 0
    selected = master.loc[master["selected_for_full_download"].astype(bool), "symbol"].astype(str).str.zfill(6)
    for symbol in selected.sort_values():
        raw_path = raw_root / "prices" / "raw" / f"{symbol}.parquet"
        adjusted_path = raw_root / "prices" / "adjusted" / f"{symbol}.parquet"
        if not raw_path.exists() or not adjusted_path.exists():
            continue
        raw = pd.read_parquet(raw_path)
        adjusted = pd.read_parquet(adjusted_path)
        panel = merge_baostock_raw_adjusted(raw, adjusted)
        if panel.empty:
            continue
        panel["year"] = pd.to_datetime(panel["date"]).dt.year
        for year, group in panel.groupby("year", sort=True):
            path = output / "market_panel" / f"year={int(year)}" / f"{symbol}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            group.drop(columns=["year"]).to_parquet(path, index=False)
            total_rows += len(group)
    return int(total_rows)


def _write_membership_dataset(frame: pd.DataFrame, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path / "part.parquet", index=False)


def _write_eligibility_partitions(output: Path, effective_membership: pd.DataFrame) -> None:
    market_root = output / "market_panel"
    eligibility_root = output / "eligibility_daily"
    if not market_root.exists():
        return
    membership = effective_membership.copy()
    membership["date"] = pd.to_datetime(membership["date"], errors="coerce")
    for year_dir in sorted(market_root.glob("year=*")):
        year = int(year_dir.name.split("=", 1)[1])
        panel = pd.concat([pd.read_parquet(path) for path in year_dir.glob("*.parquet")], ignore_index=True)
        members = membership.loc[membership["date"].dt.year.eq(year)].copy()
        eligibility = build_daily_eligibility(panel, members)
        path = eligibility_root / f"year={year}"
        path.mkdir(parents=True, exist_ok=True)
        eligibility.to_parquet(path / "part.parquet", index=False)


def _copy_benchmark(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return
    for path in source.glob("*.parquet"):
        shutil.copy2(path, target / path.name)


def _build_manifest(
    output: Path,
    raw_root: Path,
    master: pd.DataFrame,
    row_count: int,
    raw_manifest: dict[str, Any],
    universe: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    partition_list = sorted(path.name for path in (output / "market_panel").glob("year=*")) if (output / "market_panel").exists() else []
    dependencies = {
        "python": sys.version.split()[0],
        "pandas": metadata.version("pandas"),
        "numpy": metadata.version("numpy"),
        "pyarrow": metadata.version("pyarrow"),
        "matplotlib": metadata.version("matplotlib"),
        "baostock": metadata.version("baostock"),
    }
    files = [path for path in (output / "market_panel").rglob("*.parquet")] if (output / "market_panel").exists() else []
    return {
        "dataset_id": DATASET_ID,
        "real_data": True,
        "research_cutoff": "2025-12-31",
        "universe_definition": "monthly HS300 + CSI500 dynamic union",
        "snapshot_effective_rule": "month-end snapshot effective from next trading day; effective membership clips IPO/outDate/security-type violations",
        "provider": "baostock",
        "provider_package_version": dependencies["baostock"],
        "provider_internal_version": raw_manifest.get("provider_version"),
        "requested_date_range": {"start": "2014-01-01", "end": "2025-12-31"},
        "actual_row_count": int(row_count),
        "symbol_master_count": int(len(master)),
        "successful_symbol_count": int(raw_manifest.get("successful_symbol_count", 0)),
        "failed_symbol_count": int(raw_manifest.get("failed_symbol_count", 0)),
        "row_counts": {
            "market_panel": int(row_count),
            "membership_raw_daily": int(len(universe["membership_raw_daily"])),
            "membership_effective_daily": int(len(universe["membership_effective_daily"])),
        },
        "partition_list": partition_list,
        "eligibility_definition": "eligible_for_signal = effective member, open/valid quote, not ST; can_sell_base ignores membership and ST",
        "raw_adjustment_flag": "3",
        "adjusted_price_flag": "1",
        "source_comparison_summary": _read_json(Path("artifacts") / "cross_source_validation_v2" / "summary.json"),
        "git_commit": current_git_commit(),
        "python_version": platform.python_version(),
        "dependency_versions": dependencies,
        "creation_time_utc": retrieved_at_utc(),
        "file_hashes": hash_files(Path.cwd(), files[:2000]),
        "raw_download_manifest": raw_manifest,
        "raw_root": raw_root.as_posix(),
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
