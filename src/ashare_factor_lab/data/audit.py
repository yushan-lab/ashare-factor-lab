"""Audit reports for real A-share panels."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from ashare_factor_lab.data.manifest import public_manifest, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_TITLE_SUFFIX = "Real A-share public data; not an execution-grade vendor feed"
_REQUIRED_MARKET_COLUMNS = {
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "volume",
    "amount",
    "is_tradable",
    "source",
}


@dataclass(frozen=True)
class AuditResult:
    metrics: dict[str, Any]
    errors: list[dict[str, Any]]
    warnings: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "errors": self.errors,
            "warnings": self.warnings,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
        }


def audit_real_panel(
    panel: pd.DataFrame,
    universe: pd.DataFrame,
    output_dir: Path | None = None,
    manifest: dict[str, Any] | None = None,
) -> AuditResult:
    """Audit a real-data market panel against a daily universe."""

    panel = panel.copy()
    universe = universe.copy()
    if "date" in panel.columns:
        panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    if "date" in universe.columns:
        universe["date"] = pd.to_datetime(universe["date"], errors="coerce")

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    missing_columns = sorted(_REQUIRED_MARKET_COLUMNS.difference(panel.columns))
    if missing_columns:
        errors.append(
            {
                "code": "missing_critical_fields",
                "message": f"Missing market panel fields: {', '.join(missing_columns)}",
                "row_count": 0,
            }
        )

    duplicate_count = _duplicate_count(panel)
    if duplicate_count:
        errors.append(
            {
                "code": "duplicate_date_symbol",
                "message": "Duplicate date-symbol rows found",
                "row_count": duplicate_count,
            }
        )

    invalid_ohlc_count = _invalid_ohlc_count(panel)
    if invalid_ohlc_count:
        errors.append(
            {
                "code": "invalid_ohlc",
                "message": "Raw OHLC values are non-finite, non-positive, or violate high/low bounds",
                "row_count": invalid_ohlc_count,
            }
        )

    invalid_volume_amount_count = _invalid_volume_amount_count(panel)
    if invalid_volume_amount_count:
        errors.append(
            {
                "code": "invalid_volume_amount",
                "message": "volume and amount must be finite and non-negative",
                "row_count": invalid_volume_amount_count,
            }
        )

    if len(panel) == 0:
        errors.append(
            {
                "code": "empty_real_market_panel",
                "message": "Pilot market panel has no real rows",
                "row_count": 0,
            }
        )

    if "source" in panel.columns:
        synthetic_count = int(panel["source"].astype("string").str.lower().eq("synthetic").fillna(False).sum())
        if synthetic_count:
            errors.append(
                {
                    "code": "synthetic_data_detected",
                    "message": "Synthetic rows cannot be marked as real data",
                    "row_count": synthetic_count,
                }
            )

    raw_hfq_missing_count = _raw_hfq_missing_count(panel)
    if raw_hfq_missing_count:
        warnings.append(
            {
                "code": "raw_hfq_date_mismatch",
                "message": "Some rows are missing hfq adjusted prices",
                "row_count": raw_hfq_missing_count,
            }
        )

    member_missing_count, non_member_price_count = _membership_price_mismatches(panel, universe)
    if member_missing_count:
        warnings.append(
            {
                "code": "member_missing_prices",
                "message": "Some universe member date-symbol rows have no market price",
                "row_count": member_missing_count,
            }
        )

    if manifest and int(manifest.get("failed_symbol_count", 0) or 0) > 0:
        warnings.append(
            {
                "code": "symbol_download_failures",
                "message": "Some symbols failed during download",
                "row_count": int(manifest.get("failed_symbol_count", 0) or 0),
            }
        )

    short_history_count = _short_history_count(panel)
    if short_history_count:
        warnings.append(
            {
                "code": "short_symbol_history",
                "message": "Some symbols have fewer than 30 rows",
                "row_count": short_history_count,
            }
        )

    extreme_return_count = _extreme_return_count(panel)
    if extreme_return_count:
        warnings.append(
            {
                "code": "extreme_finite_returns",
                "message": "Some finite single-day adjusted returns exceed 30%",
                "row_count": extreme_return_count,
            }
        )

    metrics = _metrics(
        panel=panel,
        universe=universe,
        duplicate_count=duplicate_count,
        invalid_ohlc_count=invalid_ohlc_count,
        invalid_volume_amount_count=invalid_volume_amount_count,
        raw_hfq_missing_count=raw_hfq_missing_count,
        member_missing_count=member_missing_count,
        non_member_price_count=non_member_price_count,
        manifest=manifest,
    )

    result = AuditResult(metrics=metrics, errors=errors, warnings=warnings)
    if output_dir is not None:
        _write_audit_artifacts(result, panel, universe, Path(output_dir), manifest)
    return result


def _metrics(
    panel: pd.DataFrame,
    universe: pd.DataFrame,
    duplicate_count: int,
    invalid_ohlc_count: int,
    invalid_volume_amount_count: int,
    raw_hfq_missing_count: int,
    member_missing_count: int,
    non_member_price_count: int,
    manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    coverage_by_date = (
        panel.groupby("date")["symbol"].nunique().sort_index()
        if {"date", "symbol"}.issubset(panel.columns)
        else pd.Series(dtype=int)
    )
    universe_size = (
        universe.groupby("date")["symbol"].nunique().sort_index()
        if {"date", "symbol"}.issubset(universe.columns)
        else pd.Series(dtype=int)
    )
    per_symbol_dates = _per_symbol_date_ranges(panel)
    missingness = _missingness_by_symbol(panel, universe)

    first_date = panel["date"].min() if "date" in panel.columns and not panel.empty else pd.NaT
    last_date = panel["date"].max() if "date" in panel.columns and not panel.empty else pd.NaT
    successful = int(manifest.get("successful_symbol_count", 0)) if manifest else int(panel["symbol"].nunique()) if "symbol" in panel.columns else 0
    requested = int(manifest.get("requested_symbol_count", successful)) if manifest else successful

    return {
        "total_rows": int(len(panel)),
        "symbol_count": int(panel["symbol"].nunique()) if "symbol" in panel.columns else 0,
        "start_date": _date_or_none(first_date),
        "end_date": _date_or_none(last_date),
        "coverage_by_date": _series_to_date_dict(coverage_by_date),
        "per_symbol_date_range": per_symbol_dates,
        "duplicate_date_symbol": int(duplicate_count),
        "invalid_ohlc_count": int(invalid_ohlc_count),
        "invalid_volume_amount_count": int(invalid_volume_amount_count),
        "raw_hfq_unaligned_count": int(raw_hfq_missing_count),
        "non_tradable_count": int((~panel["is_tradable"].astype(bool)).sum()) if "is_tradable" in panel.columns else 0,
        "missing_trading_day_ratio_by_symbol": missingness,
        "member_missing_price_count": int(member_missing_count),
        "non_member_price_count": int(non_member_price_count),
        "download_success_rate": float(successful / requested) if requested else 0.0,
        "snapshot_count": int(universe["source_snapshot_date"].nunique()) if "source_snapshot_date" in universe.columns else 0,
        "universe_size_by_date": _series_to_date_dict(universe_size),
        "non_akshare_source_count": int(
            (~panel["source"].astype("string").eq("akshare").fillna(False)).sum()
        )
        if "source" in panel.columns
        else len(panel),
    }


def _duplicate_count(panel: pd.DataFrame) -> int:
    if {"date", "symbol"}.issubset(panel.columns):
        return int(panel.duplicated(["date", "symbol"], keep=False).sum())
    return 0


def _invalid_ohlc_count(panel: pd.DataFrame) -> int:
    columns = ["open", "high", "low", "close"]
    if not set(columns).issubset(panel.columns):
        return len(panel)
    ohlc = panel.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    finite = pd.DataFrame(np.isfinite(ohlc.to_numpy(dtype=float)), columns=columns, index=panel.index)
    positive = ohlc > 0
    valid_value = (finite & positive).all(axis=1)
    valid_bounds = (ohlc["high"] >= ohlc[["open", "close", "low"]].max(axis=1)) & (
        ohlc["low"] <= ohlc[["open", "close", "high"]].min(axis=1)
    )
    return int((~(valid_value & valid_bounds)).sum())


def _invalid_volume_amount_count(panel: pd.DataFrame) -> int:
    if not {"volume", "amount"}.issubset(panel.columns):
        return len(panel)
    volume = pd.to_numeric(panel["volume"], errors="coerce")
    amount = pd.to_numeric(panel["amount"], errors="coerce")
    valid = (
        np.isfinite(volume.to_numpy(dtype=float))
        & np.isfinite(amount.to_numpy(dtype=float))
        & (volume >= 0)
        & (amount >= 0)
    )
    return int((~pd.Series(valid, index=panel.index)).sum())


def _raw_hfq_missing_count(panel: pd.DataFrame) -> int:
    adj_columns = ["adj_open", "adj_high", "adj_low", "adj_close"]
    if not set(adj_columns).issubset(panel.columns):
        return len(panel)
    return int(panel.loc[:, adj_columns].isna().any(axis=1).sum())


def _membership_price_mismatches(panel: pd.DataFrame, universe: pd.DataFrame) -> tuple[int, int]:
    if not {"date", "symbol"}.issubset(panel.columns) or not {"date", "symbol"}.issubset(universe.columns):
        return 0, 0
    price_keys = panel.loc[:, ["date", "symbol"]].drop_duplicates()
    universe_keys = universe.loc[:, ["date", "symbol"]].drop_duplicates()
    missing = universe_keys.merge(price_keys, on=["date", "symbol"], how="left", indicator=True)
    extra = price_keys.merge(universe_keys, on=["date", "symbol"], how="left", indicator=True)
    return int(missing["_merge"].eq("left_only").sum()), int(extra["_merge"].eq("left_only").sum())


def _short_history_count(panel: pd.DataFrame) -> int:
    if "symbol" not in panel.columns:
        return 0
    counts = panel.groupby("symbol").size()
    return int((counts < 30).sum())


def _extreme_return_count(panel: pd.DataFrame) -> int:
    if not {"symbol", "date", "adj_close"}.issubset(panel.columns):
        return 0
    ordered = panel.sort_values(["symbol", "date"])
    returns = ordered.groupby("symbol")["adj_close"].pct_change()
    return int((returns.replace([np.inf, -np.inf], np.nan).abs() > 0.30).sum())


def _per_symbol_date_ranges(panel: pd.DataFrame) -> dict[str, dict[str, str | None]]:
    if not {"symbol", "date"}.issubset(panel.columns):
        return {}
    grouped = panel.groupby("symbol")["date"]
    return {
        str(symbol): {
            "first_date": _date_or_none(values.min()),
            "last_date": _date_or_none(values.max()),
        }
        for symbol, values in grouped
    }


def _missingness_by_symbol(panel: pd.DataFrame, universe: pd.DataFrame) -> dict[str, float]:
    if not {"date", "symbol"}.issubset(panel.columns) or not {"date", "symbol"}.issubset(universe.columns):
        return {}
    price_keys = panel.loc[:, ["date", "symbol"]].drop_duplicates()
    merged = universe.loc[:, ["date", "symbol"]].drop_duplicates().merge(
        price_keys.assign(has_price=True),
        on=["date", "symbol"],
        how="left",
    )
    if merged.empty:
        return {}
    ratios = 1.0 - merged.assign(has_price=merged["has_price"].fillna(False)).groupby("symbol")[
        "has_price"
    ].mean()
    return {str(symbol): float(value) for symbol, value in ratios.sort_index().items()}


def _series_to_date_dict(series: pd.Series) -> dict[str, int]:
    return {pd.Timestamp(index).strftime("%Y-%m-%d"): int(value) for index, value in series.items()}


def _date_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _write_audit_artifacts(
    result: AuditResult,
    panel: pd.DataFrame,
    universe: pd.DataFrame,
    output_dir: Path,
    manifest: dict[str, Any] | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "audit.json", result.to_dict())
    (output_dir / "audit.md").write_text(_audit_markdown(result), encoding="utf-8")
    if manifest is not None:
        write_json(output_dir / "manifest_public.json", public_manifest(manifest))
    else:
        write_json(output_dir / "manifest_public.json", {"real_data": True, "provider": "akshare"})

    _plot_universe_size(universe, output_dir / "universe_size.png")
    _plot_coverage(panel, output_dir / "coverage_by_date.png")
    _plot_missingness(panel, universe, output_dir / "missingness_by_symbol.png")
    _write_bundle(output_dir)


def _audit_markdown(result: AuditResult) -> str:
    metrics = result.metrics
    return "\n".join(
        [
            "# Real Data Audit",
            "",
            _TITLE_SUFFIX,
            "",
            f"- Rows: {metrics.get('total_rows', 0)}",
            f"- Symbols: {metrics.get('symbol_count', 0)}",
            f"- Date range: {metrics.get('start_date')} to {metrics.get('end_date')}",
            f"- Duplicate date-symbol rows: {metrics.get('duplicate_date_symbol', 0)}",
            f"- Errors: {len(result.errors)}",
            f"- Warnings: {len(result.warnings)}",
            "",
            "## Errors",
            json.dumps(result.errors, indent=2, ensure_ascii=False),
            "",
            "## Warnings",
            json.dumps(result.warnings, indent=2, ensure_ascii=False),
            "",
        ]
    )


def _plot_universe_size(universe: pd.DataFrame, path: Path) -> None:
    series = (
        universe.groupby("date")["symbol"].nunique().sort_index()
        if {"date", "symbol"}.issubset(universe.columns) and not universe.empty
        else pd.Series(dtype=int)
    )
    _line_plot(series, path, f"Universe size - {_TITLE_SUFFIX}", ylabel="symbols")


def _plot_coverage(panel: pd.DataFrame, path: Path) -> None:
    series = (
        panel.groupby("date")["symbol"].nunique().sort_index()
        if {"date", "symbol"}.issubset(panel.columns) and not panel.empty
        else pd.Series(dtype=int)
    )
    _line_plot(series, path, f"Price coverage by date - {_TITLE_SUFFIX}", ylabel="symbols")


def _plot_missingness(panel: pd.DataFrame, universe: pd.DataFrame, path: Path) -> None:
    missingness = _missingness_by_symbol(panel, universe)
    series = pd.Series(missingness).sort_values(ascending=False).head(50)
    plt.figure(figsize=(10, 5))
    if not series.empty:
        series.plot(kind="bar")
    plt.title(f"Missingness by symbol - {_TITLE_SUFFIX}")
    plt.ylabel("missing ratio")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _line_plot(series: pd.Series, path: Path, title: str, ylabel: str) -> None:
    plt.figure(figsize=(10, 5))
    if not series.empty:
        series.plot()
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _write_bundle(output_dir: Path) -> None:
    bundle_path = output_dir.parent / "real_data_pilot_bundle.zip"
    files = [
        "audit.json",
        "audit.md",
        "manifest_public.json",
        "universe_size.png",
        "coverage_by_date.png",
        "missingness_by_symbol.png",
    ]
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in files:
            path = output_dir / filename
            if path.exists():
                archive.write(path, arcname=f"real_data_pilot/{filename}")
