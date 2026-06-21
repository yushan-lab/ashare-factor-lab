"""Command-line tools for local demos."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import pandas as pd

from ashare_factor_lab.data.audit import audit_real_panel
from ashare_factor_lab.data.baostock_pilot import (
    download_baostock_mini_pilot,
    probe_baostock_sources,
    write_mini_audit_artifacts,
)
from ashare_factor_lab.data.cni_probe import analyze_cni_probe, write_cni_probe_artifacts
from ashare_factor_lab.data.downloader import DownloadConfig, download_real_dataset
from ashare_factor_lab.data.eligibility import build_daily_eligibility
from ashare_factor_lab.data.full_audit import audit_full_snapshot
from ashare_factor_lab.data.full_downloader import FullDownloadConfig, download_baostock_full
from ashare_factor_lab.data.full_snapshot import build_full_snapshot
from ashare_factor_lab.data.historical_universe import build_historical_universe_dataset
from ashare_factor_lab.data.manifest import retrieved_at_utc, read_json, write_json
from ashare_factor_lab.data.medium_pilot import download_baostock_medium_pilot, write_medium_audit_artifacts
from ashare_factor_lab.data.nonmember_analysis import explain_nonmember_rows
from ashare_factor_lab.data.provider_selection import select_real_data_provider, write_provider_decision
from ashare_factor_lab.data.providers.akshare_provider import AkshareProvider
from ashare_factor_lab.data.providers.baostock_provider import BaostockProvider
from ashare_factor_lab.data.synthetic import generate_synthetic_panel
from ashare_factor_lab.data.validation import validate_panel


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ashare-factor-lab")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("generate-demo", help="Generate deterministic demo data")
    demo_parser.add_argument("--output", required=True, type=Path, help="Output directory")

    download_parser = subparsers.add_parser("download-real", help="Download real AKShare data")
    download_parser.add_argument("--index-code", required=True)
    download_parser.add_argument("--start-date", required=True)
    download_parser.add_argument("--end-date", required=True)
    download_parser.add_argument("--output", required=True, type=Path)
    download_parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    download_parser.add_argument("--max-symbols", type=int, default=None)
    download_parser.add_argument("--sleep-seconds", type=float, default=0.2)
    download_parser.add_argument("--max-retries", type=int, default=5)
    download_parser.add_argument("--refresh", action="store_true")

    audit_parser = subparsers.add_parser("audit-real", help="Audit processed real market data")
    audit_parser.add_argument("--input", required=True, type=Path)
    audit_parser.add_argument("--universe", required=True, type=Path)
    audit_parser.add_argument("--output", required=True, type=Path)
    audit_parser.add_argument("--manifest", type=Path, default=None)
    audit_parser.add_argument("--eligibility", type=Path, default=None)

    summary_parser = subparsers.add_parser("show-data-summary", help="Print a compact manifest summary")
    summary_parser.add_argument("--manifest", required=True, type=Path)

    cni_probe_parser = subparsers.add_parser("probe-cni-universe", help="Probe CNI universe endpoints")
    cni_probe_parser.add_argument("--index-code", required=True)
    cni_probe_parser.add_argument("--cutoff-date", required=True)
    cni_probe_parser.add_argument("--output", required=True, type=Path)

    source_probe_parser = subparsers.add_parser("probe-real-sources", help="Probe CNI and Baostock source viability")
    source_probe_parser.add_argument("--start-date", required=True)
    source_probe_parser.add_argument("--end-date", required=True)
    source_probe_parser.add_argument("--output", required=True, type=Path)

    mini_parser = subparsers.add_parser("download-baostock-mini-pilot", help="Download Baostock mini pilot")
    mini_parser.add_argument("--start-date", required=True)
    mini_parser.add_argument("--end-date", required=True)
    mini_parser.add_argument("--max-symbols", type=int, required=True)
    mini_parser.add_argument("--output", required=True, type=Path)

    nonmember_parser = subparsers.add_parser("explain-nonmember-rows", help="Explain market rows outside the daily universe")
    nonmember_parser.add_argument("--market-panel", required=True, type=Path)
    nonmember_parser.add_argument("--universe", required=True, type=Path)
    nonmember_parser.add_argument("--output", required=True, type=Path)

    historical_parser = subparsers.add_parser("build-historical-universe", help="Build Baostock historical HS300+CSI500 universe")
    historical_parser.add_argument("--start-date", required=True)
    historical_parser.add_argument("--end-date", required=True)
    historical_parser.add_argument("--output", required=True, type=Path)

    medium_parser = subparsers.add_parser("download-baostock-medium-pilot", help="Download Baostock 12-year medium pilot")
    medium_parser.add_argument("--start-date", required=True)
    medium_parser.add_argument("--end-date", required=True)
    medium_parser.add_argument("--max-symbols", type=int, required=True)
    medium_parser.add_argument("--output", required=True, type=Path)

    full_parser = subparsers.add_parser("download-baostock-full", help="Download full Baostock historical universe")
    full_parser.add_argument("--start-date", required=True)
    full_parser.add_argument("--end-date", required=True)
    full_parser.add_argument("--universe", required=True, type=Path)
    full_parser.add_argument("--output", required=True, type=Path)
    full_parser.add_argument("--sleep-seconds", type=float, default=0.2)
    full_parser.add_argument("--max-retries", type=int, default=5)
    full_parser.add_argument("--refresh", action="store_true")
    full_parser.add_argument("--resume", action="store_true")
    full_parser.add_argument("--start-symbol", default=None)
    full_parser.add_argument("--stop-after-symbols", type=int, default=None)

    build_full_parser = subparsers.add_parser("build-full-snapshot", help="Build processed full snapshot")
    build_full_parser.add_argument("--raw-root", required=True, type=Path)
    build_full_parser.add_argument("--universe-root", required=True, type=Path)
    build_full_parser.add_argument("--output", required=True, type=Path)

    audit_full_parser = subparsers.add_parser("audit-full-snapshot", help="Audit processed full snapshot")
    audit_full_parser.add_argument("--input", required=True, type=Path)
    audit_full_parser.add_argument("--output", required=True, type=Path)

    rebuild_universe_parser = subparsers.add_parser("rebuild-universe-derived", help="Rebuild derived universe artifacts without changing raw snapshots")
    rebuild_universe_parser.add_argument("--universe-root", required=True, type=Path)
    rebuild_universe_parser.add_argument("--start-date", required=True)
    rebuild_universe_parser.add_argument("--end-date", required=True)
    rebuild_universe_parser.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "generate-demo":
        return _generate_demo(args.output)
    if args.command == "download-real":
        return _download_real(args)
    if args.command == "audit-real":
        return _audit_real(args)
    if args.command == "show-data-summary":
        return _show_data_summary(args.manifest)
    if args.command == "probe-cni-universe":
        return _probe_cni_universe(args)
    if args.command == "probe-real-sources":
        return _probe_real_sources(args)
    if args.command == "download-baostock-mini-pilot":
        return _download_baostock_mini_pilot(args)
    if args.command == "explain-nonmember-rows":
        return _explain_nonmember_rows(args)
    if args.command == "build-historical-universe":
        return _build_historical_universe(args)
    if args.command == "download-baostock-medium-pilot":
        return _download_baostock_medium_pilot(args)
    if args.command == "download-baostock-full":
        return _download_baostock_full(args)
    if args.command == "build-full-snapshot":
        return _build_full_snapshot(args)
    if args.command == "audit-full-snapshot":
        return _audit_full_snapshot(args)
    if args.command == "rebuild-universe-derived":
        return _rebuild_universe_derived(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


def _generate_demo(output: Path) -> int:
    panel = generate_synthetic_panel(n_symbols=20, n_days=260, seed=42)
    issues = validate_panel(panel)
    errors = [issue for issue in issues if issue.severity == "error"]
    warnings = [issue for issue in issues if issue.severity == "warning"]

    output.mkdir(parents=True, exist_ok=True)
    panel_path = output / "panel.parquet"
    validation_path = output / "validation_report.json"
    summary_path = output / "summary.json"

    panel.to_parquet(panel_path, index=False)
    validation_path.write_text(
        json.dumps([asdict(issue) for issue in issues], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    duplicate_rows = int(panel.duplicated(["date", "symbol"], keep=False).sum())
    summary = {
        "rows": int(len(panel)),
        "symbols": int(panel["symbol"].nunique()),
        "start_date": panel["date"].min().strftime("%Y-%m-%d"),
        "end_date": panel["date"].max().strftime("%Y-%m-%d"),
        "tradable_ratio": float(panel["is_tradable"].mean()),
        "duplicate_rows": duplicate_rows,
        "validation_error_count": len(errors),
        "validation_warning_count": len(warnings),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        "Generated demo panel: "
        f"{summary['rows']} rows, {summary['symbols']} symbols, "
        f"{summary['start_date']} to {summary['end_date']}, "
        f"errors={summary['validation_error_count']}, "
        f"warnings={summary['validation_warning_count']}"
    )
    print(f"Output: {output}")
    return 0


def _download_real(args: argparse.Namespace) -> int:
    try:
        provider = AkshareProvider()
        config = DownloadConfig(
            index_code=args.index_code,
            start_date=args.start_date,
            end_date=args.end_date,
            output=args.output,
            mode=args.mode,
            max_symbols=args.max_symbols if args.max_symbols is not None else (50 if args.mode == "pilot" else None),
            sleep_seconds=args.sleep_seconds,
            max_retries=args.max_retries,
            refresh=args.refresh,
        )
        manifest = download_real_dataset(provider, config)
    except Exception as exc:
        failure_path = args.output / "manifests" / "failures.json"
        write_json(
            failure_path,
            [
                {
                    "scope": "dataset",
                    "error": str(exc),
                    "recorded_at_utc": retrieved_at_utc(),
                }
            ],
        )
        print(f"Real data download failed: {exc}", file=sys.stderr)
        print(f"Failure report: {failure_path}", file=sys.stderr)
        return 1

    print(
        "Downloaded real AKShare data: "
        f"{manifest['successful_symbol_count']}/{manifest['requested_symbol_count']} symbols, "
        f"{manifest['processed_row_count']} rows, "
        f"{manifest['first_data_date']} to {manifest['last_data_date']}"
    )
    print(f"AKShare version: {manifest['akshare_version']}")
    print(f"Benchmark endpoint: {manifest['benchmark_endpoint']}")
    print(f"Manifest: {args.output / 'manifests' / 'download_manifest.json'}")

    if args.mode == "pilot" and manifest["requested_symbol_count"] >= 45 and manifest["successful_symbol_count"] < 45:
        print("Pilot download did not meet the 45/50 success threshold.", file=sys.stderr)
        return 1
    if manifest["processed_row_count"] == 0:
        print("Pilot download produced no real market rows.", file=sys.stderr)
        return 1
    return 0


def _audit_real(args: argparse.Namespace) -> int:
    if not args.input.exists():
        print(f"Market panel not found: {args.input}", file=sys.stderr)
        return 1
    if not args.universe.exists():
        print(f"Universe panel not found: {args.universe}", file=sys.stderr)
        return 1

    manifest_path = args.manifest or _default_manifest_path(args.input)
    manifest = read_json(manifest_path) if manifest_path.exists() else None
    if args.eligibility is not None:
        if not args.eligibility.exists():
            print(f"Eligibility panel not found: {args.eligibility}", file=sys.stderr)
            return 1
        error_count = write_medium_audit_artifacts(args.input, args.universe, args.eligibility, args.output, manifest_path)
        result = audit_real_panel(pd.read_parquet(args.input), pd.read_parquet(args.universe), manifest=manifest)
    elif "baostock_mini_pilot" in args.input.as_posix():
        error_count = write_mini_audit_artifacts(args.input, args.universe, args.output, manifest_path)
        result = audit_real_panel(pd.read_parquet(args.input), pd.read_parquet(args.universe), manifest=manifest)
    else:
        panel = pd.read_parquet(args.input)
        universe = pd.read_parquet(args.universe)
        result = audit_real_panel(panel, universe, output_dir=args.output, manifest=manifest)
        error_count = len(result.errors)

    print(
        "Audit complete: "
        f"errors={len(result.errors)}, warnings={len(result.warnings)}, "
        f"rows={result.metrics['total_rows']}, symbols={result.metrics['symbol_count']}"
    )
    print(f"Audit output: {args.output}")
    if error_count:
        return 1
    return 0


def _show_data_summary(manifest_path: Path) -> int:
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}", file=sys.stderr)
        return 1
    manifest = read_json(manifest_path)
    fields = [
        "dataset_id",
        "real_data",
        "provider",
        "akshare_version",
        "index_code",
        "requested_start_date",
        "requested_end_date",
        "benchmark_endpoint",
        "requested_symbol_count",
        "successful_symbol_count",
        "failed_symbol_count",
        "processed_row_count",
        "first_data_date",
        "last_data_date",
        "content_sha256",
    ]
    for field in fields:
        print(f"{field}: {manifest.get(field)}")
    return 0


def _default_manifest_path(input_path: Path | None = None) -> Path:
    if input_path is not None and "baostock_mini_pilot" in input_path.as_posix():
        return Path("data") / "raw" / "baostock" / "mini_pilot" / "download_manifest.json"
    if input_path is not None and "baostock_medium_pilot" in input_path.as_posix():
        return Path("data") / "raw" / "baostock" / "medium_pilot" / "download_manifest.json"
    return Path("data") / "raw" / "akshare" / "guozheng1000" / "manifests" / "download_manifest.json"


def _probe_cni_universe(args: argparse.Namespace) -> int:
    provider = AkshareProvider()
    try:
        index_metadata = provider.index_all_cni()
        historical_samples = provider.universe_hist(args.index_code)
        historical_adjustments = provider.universe_adjustments(args.index_code)
        analysis = analyze_cni_probe(
            index_code=args.index_code,
            cutoff_date=args.cutoff_date,
            index_metadata=index_metadata,
            historical_samples=historical_samples,
            historical_adjustments=historical_adjustments,
        )
        analysis["akshare_version"] = provider.version
        write_cni_probe_artifacts(
            args.output,
            index_metadata=index_metadata,
            historical_samples=historical_samples,
            historical_adjustments=historical_adjustments,
            analysis=analysis,
        )
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(
            args.output / "cni_probe.json",
            {"index_code": args.index_code, "cni_usable": False, "error": str(exc), "akshare_version": provider.version},
        )
        print(f"CNI probe failed: {exc}", file=sys.stderr)
        return 1
    print(
        "CNI probe complete: "
        f"usable={analysis['cni_usable']}, reason={analysis['failure_reason']}, "
        f"output={args.output}"
    )
    return 0


def _probe_real_sources(args: argparse.Namespace) -> int:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cni_path = output / "cni" / "cni_probe.json"
    if cni_path.exists():
        cni_probe = read_json(cni_path)
    else:
        cni_probe = {"cni_usable": False, "failure_reason": "cni_probe_not_run"}

    provider = BaostockProvider()
    baostock_probe = probe_baostock_sources(provider, args.start_date, args.end_date)
    write_json(output / "baostock_probe.json", baostock_probe)
    (output / "baostock_probe.md").write_text(
        json.dumps(baostock_probe, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    decision = select_real_data_provider(cni_probe, baostock_probe)
    write_provider_decision(output, decision)
    if decision["status"] == "manual_runtime_required":
        _write_autodl_runbook()
    print(
        "Provider probe complete: "
        f"selected={decision['selected_universe_provider']}, status={decision['status']}"
    )
    return 0 if decision["selected_universe_provider"] is not None else 1


def _download_baostock_mini_pilot(args: argparse.Namespace) -> int:
    provider = BaostockProvider()
    try:
        manifest = download_baostock_mini_pilot(
            provider=provider,
            start_date=args.start_date,
            end_date=args.end_date,
            max_symbols=args.max_symbols,
            output=args.output,
        )
    except Exception as exc:
        failure_path = args.output / "failures.json"
        write_json(failure_path, [{"scope": "baostock_mini_pilot", "error": str(exc), "recorded_at_utc": retrieved_at_utc()}])
        _write_autodl_runbook()
        print(f"Baostock mini-pilot failed: {exc}", file=sys.stderr)
        print(f"Failure report: {failure_path}", file=sys.stderr)
        return 1
    print(
        "Baostock mini-pilot complete: "
        f"{manifest['successful_symbol_count']}/{manifest['requested_symbol_count']} symbols, "
        f"rows={manifest['row_count']}, "
        f"range={manifest['actual_start_date']} to {manifest['actual_end_date']}"
    )
    if manifest["successful_symbol_count"] < max(1, args.max_symbols - 1):
        return 1
    return 0


def _explain_nonmember_rows(args: argparse.Namespace) -> int:
    if not args.market_panel.exists():
        print(f"Market panel not found: {args.market_panel}", file=sys.stderr)
        return 1
    if not args.universe.exists():
        print(f"Universe panel not found: {args.universe}", file=sys.stderr)
        return 1
    market = pd.read_parquet(args.market_panel)
    universe = pd.read_parquet(args.universe)
    eligibility = build_daily_eligibility(market, universe)
    if "baostock_mini_pilot" in args.market_panel.as_posix():
        eligibility_path = Path("data") / "processed" / "baostock_mini_pilot" / "eligibility_daily.parquet"
        eligibility_path.parent.mkdir(parents=True, exist_ok=True)
        eligibility.to_parquet(eligibility_path, index=False)
    result = explain_nonmember_rows(market, universe, eligibility=eligibility, output_dir=args.output)
    summary = result["summary"]
    print(
        "Non-member analysis complete: "
        f"rows={summary['nonmember_row_count']}, ratio={summary['nonmember_ratio']:.4f}, "
        f"signal_eligible_nonmember={summary['signal_eligible_nonmember_count']}"
    )
    print(f"Output: {args.output}")
    return 1 if result["errors"] else 0


def _build_historical_universe(args: argparse.Namespace) -> int:
    provider = BaostockProvider()
    try:
        result = build_historical_universe_dataset(
            provider=provider,
            start_date=args.start_date,
            end_date=args.end_date,
            output_dir=args.output,
        )
    except Exception as exc:
        failure_path = args.output / "snapshot_failures.json"
        write_json(failure_path, [{"scope": "historical_universe", "error": str(exc), "recorded_at_utc": retrieved_at_utc()}])
        _write_autodl_runbook()
        print(f"Historical universe build failed: {exc}", file=sys.stderr)
        return 1
    audit = result["audit"]
    metrics = audit["metrics"]
    print(
        "Historical universe complete: "
        f"snapshots={metrics['snapshot_count']}, unique_hashes={metrics['unique_snapshot_hash_count']}, "
        f"symbols={metrics['all_historical_symbol_count']}, errors={audit['error_count']}"
    )
    print(f"Output: {args.output}")
    return 1 if audit["error_count"] else 0


def _download_baostock_medium_pilot(args: argparse.Namespace) -> int:
    provider = BaostockProvider()
    try:
        manifest = download_baostock_medium_pilot(
            provider=provider,
            start_date=args.start_date,
            end_date=args.end_date,
            max_symbols=args.max_symbols,
            output=args.output,
        )
    except Exception as exc:
        failure_path = args.output / "failures.json"
        write_json(failure_path, [{"scope": "baostock_medium_pilot", "error": str(exc), "recorded_at_utc": retrieved_at_utc()}])
        _write_autodl_runbook()
        print(f"Baostock medium-pilot failed: {exc}", file=sys.stderr)
        print(f"Failure report: {failure_path}", file=sys.stderr)
        return 1
    print(
        "Baostock medium-pilot complete: "
        f"{manifest['successful_symbol_count']}/{manifest['requested_symbol_count']} symbols, "
        f"rows={manifest['row_count']}, "
        f"range={manifest['actual_start_date']} to {manifest['actual_end_date']}"
    )
    if manifest["successful_symbol_count"] < max(1, args.max_symbols - 5):
        return 1
    return 0


def _download_baostock_full(args: argparse.Namespace) -> int:
    provider = BaostockProvider()
    try:
        manifest = download_baostock_full(
            provider,
            FullDownloadConfig(
                start_date=args.start_date,
                end_date=args.end_date,
                universe=args.universe,
                output=args.output,
                sleep_seconds=args.sleep_seconds,
                max_retries=args.max_retries,
                refresh=args.refresh,
                resume=True,
                start_symbol=args.start_symbol,
                stop_after_symbols=args.stop_after_symbols,
            ),
        )
    except Exception as exc:
        failure_path = args.output / "manifests" / "failures.json"
        write_json(failure_path, [{"scope": "baostock_full", "error": str(exc), "recorded_at_utc": retrieved_at_utc()}])
        print(f"Baostock full download failed: {exc}", file=sys.stderr)
        return 1
    print(
        "Baostock full download progress: "
        f"completed={manifest['completed_symbol_count']}/{manifest['attempted_symbol_count']}, "
        f"failed={manifest['failed_symbol_count']}, "
        f"symbol_master={manifest['symbol_master_count']}"
    )
    print(f"Progress: {args.output / 'manifests' / 'progress.json'}")
    return 0


def _build_full_snapshot(args: argparse.Namespace) -> int:
    try:
        manifest = build_full_snapshot(args.raw_root, args.universe_root, args.output)
    except Exception as exc:
        print(f"Full snapshot build failed: {exc}", file=sys.stderr)
        return 1
    print(
        "Full snapshot build complete: "
        f"rows={manifest['actual_row_count']}, "
        f"symbols={manifest['symbol_master_count']}, "
        f"partitions={len(manifest['partition_list'])}"
    )
    return 0


def _audit_full_snapshot(args: argparse.Namespace) -> int:
    try:
        result = audit_full_snapshot(args.input, args.output)
    except Exception as exc:
        print(f"Full snapshot audit failed: {exc}", file=sys.stderr)
        return 1
    metrics = result["metrics"]
    print(
        "Full snapshot audit complete: "
        f"errors={result['error_count']}, warnings={result['warning_count']}, "
        f"rows={metrics['total_market_rows']}, "
        f"record_coverage={metrics['member_session_record_coverage']:.6f}, "
        f"open_quote_coverage={metrics['open_member_session_valid_quote_coverage']:.6f}"
    )
    print(f"Audit output: {args.output}")
    return 1 if result["error_count"] else 0


def _rebuild_universe_derived(args: argparse.Namespace) -> int:
    if not args.force:
        print("Refusing to rebuild derived universe artifacts without --force.", file=sys.stderr)
        return 1
    try:
        from ashare_factor_lab.data.full_universe import ensure_full_universe_artifacts

        universe = ensure_full_universe_artifacts(
            args.universe_root,
            args.start_date,
            args.end_date,
            force_rebuild_derived=True,
        )
    except Exception as exc:
        print(f"Derived universe rebuild failed: {exc}", file=sys.stderr)
        return 1
    adjustments = universe["membership_adjustments"]
    after_delist = adjustments.loc[adjustments["adjustment_reason"].eq("after_delist")]
    symbols = sorted(after_delist["symbol"].astype(str).unique().tolist()) if not after_delist.empty else []
    print(
        "Derived universe rebuild complete: "
        f"effective_rows={len(universe['membership_effective_daily'])}, "
        f"after_delist_clipped_rows={len(after_delist)}, "
        f"after_delist_symbols={symbols[:20]}"
    )
    print(f"Manifest: {args.universe_root / 'derived_rebuild_manifest.json'}")
    return 0


def _write_autodl_runbook() -> None:
    path = Path("docs") / "AUTODL_RUNBOOK.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """# AutoDL Runbook

Use a persistent Linux instance when local Windows networking blocks Baostock sockets or public data endpoints.

```bash
git clone <your-repo-url> ashare-factor-lab
cd ashare-factor-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev,real-data,baostock]"
pytest -q
python -m ashare_factor_lab.cli probe-cni-universe --index-code 399311 --cutoff-date 20251231 --output artifacts/provider_probe/cni
python -m ashare_factor_lab.cli probe-real-sources --start-date 20240101 --end-date 20251231 --output artifacts/provider_probe
python -m ashare_factor_lab.cli download-baostock-mini-pilot --start-date 20240101 --end-date 20251231 --max-symbols 20 --output data/raw/baostock/mini_pilot
python -m ashare_factor_lab.cli audit-real --input data/processed/baostock_mini_pilot/market_panel.parquet --universe data/processed/baostock_mini_pilot/universe_daily.parquet --output artifacts/real_data_mini_pilot
```

Do not use synthetic fallback and do not use cutoff-after universe snapshots.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
