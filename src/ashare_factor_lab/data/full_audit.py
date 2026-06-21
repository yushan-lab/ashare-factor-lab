"""Full frozen snapshot audit and freeze helpers."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from ashare_factor_lab.data.full_reader import load_market_panel
from ashare_factor_lab.data.manifest import public_manifest, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_TITLE_SUFFIX = "Real A-share public data; not an execution-grade vendor feed"


def compute_member_session_coverage(panel: pd.DataFrame, universe: pd.DataFrame) -> dict[str, float]:
    if panel.empty or universe.empty:
        return {
            "member_session_quote_coverage": 0.0,
            "member_session_adjusted_price_coverage": 0.0,
            "member_session_record_coverage": 0.0,
            "open_member_session_valid_quote_coverage": 0.0,
            "open_member_session_adjusted_price_coverage": 0.0,
            "suspended_member_session_rate": 0.0,
            "missing_member_record_count": 0,
        }
    market = panel.copy()
    members = universe.loc[:, ["date", "symbol"]].drop_duplicates().copy()
    market["date"] = pd.to_datetime(market["date"], errors="coerce")
    members["date"] = pd.to_datetime(members["date"], errors="coerce")
    market["symbol"] = market["symbol"].astype(str).str.zfill(6)
    members["symbol"] = members["symbol"].astype(str).str.zfill(6)
    market["raw_record_present"] = _bool_column(market, "raw_record_present", default=True)
    market["adjusted_record_present"] = _bool_column(market, "adjusted_record_present", default=False)
    market["is_suspended_placeholder"] = _suspended_placeholder(market)
    market["has_valid_quote"] = _valid_raw_quote(market)
    market["has_adjusted_price"] = _valid_adjusted_quote(market)
    tradestatus = _numeric_column(market, "tradestatus")
    market["is_open_session"] = tradestatus.eq(1) | (tradestatus.isna() & ~market["is_suspended_placeholder"])
    merged = members.merge(
        market.loc[:, ["date", "symbol", "raw_record_present", "is_open_session", "has_valid_quote", "has_adjusted_price", "is_suspended_placeholder"]],
        on=["date", "symbol"],
        how="left",
    )
    denominator = len(merged)
    record_present = merged["raw_record_present"].astype("boolean").fillna(False).astype(bool)
    open_sessions = record_present & merged["is_open_session"].astype("boolean").fillna(False).astype(bool)
    open_denominator = int(open_sessions.sum())
    suspended = record_present & merged["is_suspended_placeholder"].astype("boolean").fillna(False).astype(bool)
    return {
        "member_session_record_coverage": float(record_present.mean()) if denominator else 0.0,
        "open_member_session_valid_quote_coverage": float(merged.loc[open_sessions, "has_valid_quote"].astype("boolean").fillna(False).astype(bool).mean()) if open_denominator else 1.0,
        "open_member_session_adjusted_price_coverage": float(merged.loc[open_sessions, "has_adjusted_price"].astype("boolean").fillna(False).astype(bool).mean()) if open_denominator else 1.0,
        "suspended_member_session_rate": float(suspended.mean()) if denominator else 0.0,
        "missing_member_record_count": int((~record_present).sum()),
        "member_session_quote_coverage": float(merged["has_valid_quote"].astype("boolean").fillna(False).astype(bool).mean()) if denominator else 0.0,
        "member_session_adjusted_price_coverage": float(merged["has_adjusted_price"].astype("boolean").fillna(False).astype(bool).mean()) if denominator else 0.0,
    }


def maybe_write_freeze_marker(metadata_dir: Path, manifest: dict[str, Any], audit: dict[str, Any]) -> bool:
    metrics = audit.get("metrics", {})
    if audit.get("error_count", 0) != 0:
        return False
    if metrics.get("member_session_record_coverage", 0.0) < 0.99:
        return False
    if metrics.get("open_member_session_valid_quote_coverage", 0.0) < 0.99:
        return False
    if metrics.get("open_member_session_adjusted_price_coverage", 0.0) < 0.99:
        return False
    if metrics.get("raw_adjusted_date_mismatch_count", 0) != 0:
        return False
    if metrics.get("invalid_open_session_ohlc_count", 0) != 0:
        return False
    metadata = Path(metadata_dir)
    metadata.mkdir(parents=True, exist_ok=True)
    freeze_manifest = dict(manifest)
    freeze_manifest["audit_summary"] = {
        "error_count": audit.get("error_count", 0),
        "warning_count": audit.get("warning_count", 0),
        "member_session_record_coverage": metrics.get("member_session_record_coverage"),
        "open_member_session_valid_quote_coverage": metrics.get("open_member_session_valid_quote_coverage"),
        "open_member_session_adjusted_price_coverage": metrics.get("open_member_session_adjusted_price_coverage"),
        "raw_adjusted_date_mismatch_count": metrics.get("raw_adjusted_date_mismatch_count"),
        "invalid_open_session_ohlc_count": metrics.get("invalid_open_session_ohlc_count"),
    }
    freeze_manifest["aggregate_content_sha256"] = aggregate_hash(metadata.parent)
    (metadata / "freeze_manifest.json").write_text(json.dumps(freeze_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (metadata / "FROZEN").write_text("baostock_hs300_csi500_2014_2025_v1\n", encoding="utf-8")
    return True


def audit_full_snapshot(input_root: Path, output_dir: Path) -> dict[str, Any]:
    root = Path(input_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panel = load_market_panel(root)
    membership_effective = pd.read_parquet(root / "membership_effective_daily")
    membership_raw = pd.read_parquet(root / "membership_raw_daily")
    eligibility = pd.read_parquet(root / "eligibility_daily") if (root / "eligibility_daily").exists() else pd.DataFrame()
    master = pd.read_parquet(root / "metadata" / "universe_symbol_master.parquet")
    adjustments = pd.read_parquet(root / "metadata" / "membership_adjustments.parquet")
    manifest_path = root / "metadata" / "build_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    duplicate_count = int(panel.duplicated(["date", "symbol"], keep=False).sum()) if not panel.empty else 0
    invalid_open_ohlc = _invalid_open_session_ohlc(panel)
    suspended_placeholder_count = int(_suspended_placeholder(panel).sum()) if not panel.empty else 0
    invalid_volume_amount = _invalid_volume_amount(panel)
    raw_adjusted_mismatch = int(_bool_column(panel, "raw_adjusted_date_mismatch", default=False).sum()) if not panel.empty else 0
    coverage = compute_member_session_coverage(panel, membership_effective)
    eligible_nonmember = _eligible_nonmember_count(eligibility)
    before_ipo_effective = int(adjustments.loc[adjustments["adjustment_reason"].eq("before_ipo") & adjustments["effective_is_member"].astype(bool)].shape[0]) if not adjustments.empty else 0
    after_delist_effective = int(adjustments.loc[adjustments["adjustment_reason"].eq("after_delist") & adjustments["effective_is_member"].astype(bool)].shape[0]) if not adjustments.empty else 0
    yearly_rows = panel.assign(year=pd.to_datetime(panel["date"]).dt.year).groupby("year").size() if not panel.empty else pd.Series(dtype=int)
    missing_years = [year for year in range(2014, 2026) if int(yearly_rows.get(year, 0)) == 0]
    eligible_by_date = eligibility.groupby("date")["eligible_for_signal"].sum().sort_index() if not eligibility.empty else pd.Series(dtype=int)
    eligible_stats = _eligible_stats(eligible_by_date)

    for code, count, message in [
        ("duplicate_date_symbol", duplicate_count, "duplicate date-symbol rows"),
        ("invalid_open_session_ohlc", invalid_open_ohlc, "invalid OHLC rows on tradestatus==1 sessions"),
        ("invalid_volume_amount", invalid_volume_amount, "invalid volume/amount rows"),
        ("raw_adjusted_date_mismatch", raw_adjusted_mismatch, "raw/adjusted source dates are not aligned"),
        ("eligible_nonmember", eligible_nonmember, "eligible_for_signal rows must be members"),
        ("before_ipo_effective_membership", before_ipo_effective, "effective membership before IPO"),
        ("after_delist_effective_membership", after_delist_effective, "effective membership after delist"),
    ]:
        if count:
            errors.append({"code": code, "message": message, "row_count": int(count)})
    if coverage["member_session_record_coverage"] < 0.99:
        errors.append({"code": "member_session_record_coverage_low", "message": "member-session source row coverage below 99%", "row_count": 0})
    if coverage["open_member_session_valid_quote_coverage"] < 0.99:
        errors.append({"code": "open_member_session_valid_quote_coverage_low", "message": "open member-session valid quote coverage below 99%", "row_count": 0})
    if coverage["open_member_session_adjusted_price_coverage"] < 0.99:
        errors.append({"code": "open_member_session_adjusted_price_coverage_low", "message": "open member-session adjusted price coverage below 99%", "row_count": 0})
    if missing_years and (yearly_rows.index.max() - yearly_rows.index.min() + 1 if not yearly_rows.empty else 0) > len(yearly_rows):
        errors.append({"code": "empty_years", "message": f"empty market years: {missing_years}", "row_count": len(missing_years)})
    if len(master) >= 500 and eligible_stats["median"] is not None and eligible_stats["median"] < 500:
        errors.append({"code": "eligible_count_median_too_low", "message": "daily eligible median below 500", "row_count": 0})
    elif eligible_stats["median"] is not None and eligible_stats["median"] < 700:
        warnings.append({"code": "eligible_count_median_low", "message": "daily eligible median below 700", "row_count": 0})

    nonmember_price_count = _nonmember_price_count(panel, membership_effective)
    metrics = {
        "historical_symbol_count": int(len(master)),
        "attempted_symbol_count": int(manifest.get("raw_download_manifest", {}).get("attempted_symbol_count", len(master))),
        "successful_symbol_count": int(manifest.get("successful_symbol_count", panel["symbol"].nunique() if not panel.empty else 0)),
        "failed_symbol_count": int(manifest.get("failed_symbol_count", 0)),
        "symbol_download_success_rate": float((panel["symbol"].nunique() if not panel.empty else 0) / len(master)) if len(master) else 0.0,
        "total_market_rows": int(len(panel)),
        "start_date": _date_or_none(panel["date"].min()) if not panel.empty else None,
        "end_date": _date_or_none(panel["date"].max()) if not panel.empty else None,
        "duplicate_date_symbol": duplicate_count,
        "invalid_ohlc_count": invalid_open_ohlc,
        "invalid_open_session_ohlc_count": invalid_open_ohlc,
        "invalid_volume_amount_count": invalid_volume_amount,
        "raw_adjusted_unaligned_count": raw_adjusted_mismatch,
        "raw_adjusted_date_mismatch_count": raw_adjusted_mismatch,
        "member_session_quote_coverage": coverage["member_session_quote_coverage"],
        "member_session_adjusted_price_coverage": coverage["member_session_adjusted_price_coverage"],
        "member_session_record_coverage": coverage["member_session_record_coverage"],
        "open_member_session_valid_quote_coverage": coverage["open_member_session_valid_quote_coverage"],
        "open_member_session_adjusted_price_coverage": coverage["open_member_session_adjusted_price_coverage"],
        "suspended_member_session_rate": coverage["suspended_member_session_rate"],
        "missing_member_record_count": coverage["missing_member_record_count"],
        "suspended_placeholder_count": suspended_placeholder_count,
        "active_universe_size_by_date": _series_date_dict(membership_effective.groupby("date")["symbol"].nunique().sort_index()),
        "eligible_count_by_date": _series_date_dict(eligible_by_date),
        "eligible_count_stats": eligible_stats,
        "can_buy_base_rows": int(eligibility["can_buy_base"].astype(bool).sum()) if not eligibility.empty else 0,
        "can_sell_base_rows": int(eligibility["can_sell_base"].astype(bool).sum()) if not eligibility.empty else 0,
        "st_rows": int(eligibility["is_st"].astype(bool).sum()) if not eligibility.empty else 0,
        "suspension_rows": int((~eligibility["is_market_open_for_symbol"].astype(bool)).sum()) if not eligibility.empty else 0,
        "non_member_price_rows": nonmember_price_count,
        "before_ipo_effective_membership": before_ipo_effective,
        "after_delist_effective_membership": after_delist_effective,
        "yearly_market_rows": {str(int(year)): int(value) for year, value in yearly_rows.items()},
        "benchmark_files": len(list((root / "benchmark").glob("*.parquet"))) if (root / "benchmark").exists() else 0,
        "cross_source_status": (manifest.get("source_comparison_summary") or {}).get("status"),
        "raw_membership_rows": int(len(membership_raw)),
        "effective_membership_rows": int(len(membership_effective)),
    }
    result = {"metrics": metrics, "errors": errors, "warnings": warnings, "error_count": len(errors), "warning_count": len(warnings)}
    _write_full_audit_outputs(output, root, result, manifest, panel, membership_effective, eligibility, master, adjustments)
    maybe_write_freeze_marker(root / "metadata", {**manifest, **coverage}, result)
    return result


def aggregate_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.name != "FROZEN":
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _invalid_open_session_ohlc(panel: pd.DataFrame) -> int:
    if panel.empty:
        return 0
    tradestatus = _numeric_column(panel, "tradestatus")
    open_session = tradestatus.eq(1) | (tradestatus.isna() & ~_suspended_placeholder(panel))
    ohlc = panel.loc[:, ["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    finite = pd.DataFrame(np.isfinite(ohlc.to_numpy(dtype=float)), columns=ohlc.columns, index=panel.index)
    bounds = (ohlc["high"] >= ohlc[["open", "close", "low"]].max(axis=1)) & (
        ohlc["low"] <= ohlc[["open", "close", "high"]].min(axis=1)
    )
    valid = ((finite & (ohlc > 0)).all(axis=1) & bounds)
    return int((open_session & ~valid).sum())


def _invalid_volume_amount(panel: pd.DataFrame) -> int:
    if panel.empty:
        return 0
    volume = _numeric_column(panel, "volume")
    amount = _numeric_column(panel, "amount")
    valid = np.isfinite(volume.to_numpy(float)) & np.isfinite(amount.to_numpy(float)) & (volume >= 0) & (amount >= 0)
    return int((~pd.Series(valid, index=panel.index)).sum())


def _valid_raw_quote(panel: pd.DataFrame) -> pd.Series:
    ohlc = panel.loc[:, ["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    finite = pd.DataFrame(np.isfinite(ohlc.to_numpy(dtype=float)), columns=ohlc.columns, index=panel.index)
    volume = _numeric_column(panel, "volume")
    amount = _numeric_column(panel, "amount")
    return (finite & (ohlc > 0)).all(axis=1) & volume.gt(0) & amount.gt(0)


def _valid_adjusted_quote(panel: pd.DataFrame) -> pd.Series:
    columns = ["adj_open", "adj_high", "adj_low", "adj_close"]
    if not set(columns).issubset(panel.columns):
        return pd.Series(False, index=panel.index)
    adjusted = panel.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    finite = pd.DataFrame(np.isfinite(adjusted.to_numpy(dtype=float)), columns=columns, index=panel.index)
    return (finite & (adjusted > 0)).all(axis=1)


def _suspended_placeholder(panel: pd.DataFrame) -> pd.Series:
    if panel.empty:
        return pd.Series(dtype=bool)
    if "is_suspended_placeholder" in panel.columns:
        return panel["is_suspended_placeholder"].astype("boolean").fillna(False).astype(bool)
    tradestatus = _numeric_column(panel, "tradestatus")
    volume = _numeric_column(panel, "volume")
    amount = _numeric_column(panel, "amount")
    raw_present = _bool_column(panel, "raw_record_present", default=True)
    return raw_present & tradestatus.ne(1) & (volume.isna() | volume.eq(0)) & (amount.isna() | amount.eq(0))


def _bool_column(frame: pd.DataFrame, column: str, default: bool) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=bool)
    return frame[column].astype("boolean").fillna(default).astype(bool)


def _numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def _eligible_nonmember_count(eligibility: pd.DataFrame) -> int:
    if eligibility.empty:
        return 0
    return int((eligibility["eligible_for_signal"].astype(bool) & ~eligibility["is_member"].astype(bool)).sum())


def _nonmember_price_count(panel: pd.DataFrame, membership: pd.DataFrame) -> int:
    price_keys = panel.loc[:, ["date", "symbol"]].drop_duplicates()
    member_keys = membership.loc[:, ["date", "symbol"]].drop_duplicates()
    merged = price_keys.merge(member_keys.assign(is_member=True), on=["date", "symbol"], how="left")
    return int((~merged["is_member"].eq(True)).sum())


def _eligible_stats(series: pd.Series) -> dict[str, float | int | None]:
    if series.empty:
        return {"median": None, "p01": None, "p05": None, "minimum": None}
    return {
        "median": float(series.median()),
        "p01": float(series.quantile(0.01)),
        "p05": float(series.quantile(0.05)),
        "minimum": int(series.min()),
    }


def _write_full_audit_outputs(
    output: Path,
    root: Path,
    result: dict[str, Any],
    manifest: dict[str, Any],
    panel: pd.DataFrame,
    membership: pd.DataFrame,
    eligibility: pd.DataFrame,
    master: pd.DataFrame,
    adjustments: pd.DataFrame,
) -> None:
    write_json(output / "audit.json", result)
    (output / "audit.md").write_text(_audit_md(result), encoding="utf-8")
    (output / "data_card.md").write_text(_data_card(result), encoding="utf-8")
    write_json(output / "manifest_public.json", public_manifest(manifest))
    _symbol_coverage(panel, membership).to_parquet(output / "symbol_coverage.parquet", index=False)
    failed = master.loc[~master["symbol"].astype(str).isin(set(panel["symbol"].astype(str)) if not panel.empty else set())].copy()
    failed.to_parquet(output / "failed_symbols.parquet", index=False)
    adjustments.to_parquet(output / "membership_adjustments.parquet", index=False)
    _plot_series(panel.groupby("date")["symbol"].nunique().sort_index(), output / "coverage_by_date.png", "Coverage by date")
    if not eligibility.empty:
        _plot_series(eligibility.groupby("date")["eligible_for_signal"].sum().sort_index(), output / "eligible_count_by_date.png", "Eligible count by date")
    _plot_series(membership.groupby("date")["symbol"].nunique().sort_index(), output / "universe_size_by_date.png", "Universe size by date")
    _plot_missingness(panel, membership, output / "missingness_by_symbol.png")
    _plot_churn(membership, output / "snapshot_churn.png")
    _plot_source_comparison(manifest, output / "source_comparison.png")
    _write_bundle(output)


def _symbol_coverage(panel: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame(columns=["symbol", "member_days", "quote_days", "coverage"])
    price = panel.assign(has_price=True).loc[:, ["date", "symbol", "has_price"]].drop_duplicates()
    merged = membership.loc[:, ["date", "symbol"]].drop_duplicates().merge(price, on=["date", "symbol"], how="left")
    grouped = merged.assign(has_price=merged["has_price"].fillna(False)).groupby("symbol")["has_price"]
    return pd.DataFrame({"symbol": grouped.mean().index, "coverage": grouped.mean().values, "member_days": grouped.size().values, "quote_days": grouped.sum().values})


def _audit_md(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    return "\n".join(
        [
            "# Full Snapshot Audit",
            "",
            _TITLE_SUFFIX,
            "",
            f"- Rows: {metrics['total_market_rows']}",
            f"- Symbols: {metrics['historical_symbol_count']}",
            f"- Member source-row coverage: {metrics['member_session_record_coverage']:.6f}",
            f"- Open-session raw quote coverage: {metrics['open_member_session_valid_quote_coverage']:.6f}",
            f"- Open-session adjusted quote coverage: {metrics['open_member_session_adjusted_price_coverage']:.6f}",
            f"- Tradable-member rate (legacy quote coverage): {metrics['member_session_quote_coverage']:.6f}",
            f"- Errors: {result['error_count']}",
            f"- Warnings: {result['warning_count']}",
            "",
        ]
    )


def _data_card(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    return "\n".join(
        [
            "# Data Card: baostock_hs300_csi500_2014_2025_v1",
            "",
            "Public Baostock A-share data; not an execution-grade vendor feed.",
            "",
            f"- Date range: {metrics['start_date']} to {metrics['end_date']}",
            f"- Historical symbols: {metrics['historical_symbol_count']}",
            f"- Market rows: {metrics['total_market_rows']}",
            f"- Cross-source status: {metrics['cross_source_status']}",
            "",
            "No alpha, factor return, strategy return, or backtest result is included.",
        ]
    )


def _plot_series(series: pd.Series, path: Path, label: str) -> None:
    plt.figure(figsize=(10, 5))
    if not series.empty:
        series.plot()
    plt.title(f"{label} - {_TITLE_SUFFIX}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_missingness(panel: pd.DataFrame, membership: pd.DataFrame, path: Path) -> None:
    cov = _symbol_coverage(panel, membership)
    series = (1.0 - cov.set_index("symbol")["coverage"]).sort_values(ascending=False).head(50) if not cov.empty else pd.Series(dtype=float)
    plt.figure(figsize=(10, 5))
    if not series.empty:
        series.plot(kind="bar")
    plt.title(f"Missingness by symbol - {_TITLE_SUFFIX}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_churn(membership: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(10, 5))
    if "source_snapshot_date" in membership.columns and not membership.empty:
        frame = membership.drop_duplicates(["source_snapshot_date", "symbol"]).copy()
        frame["source_snapshot_date"] = pd.to_datetime(frame["source_snapshot_date"], errors="coerce")
        sizes = frame.groupby("source_snapshot_date")["symbol"].nunique().sort_index()
        sizes.diff().abs().fillna(0).plot()
    plt.title(f"Snapshot churn - {_TITLE_SUFFIX}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_source_comparison(manifest: dict[str, Any], path: Path) -> None:
    summary = manifest.get("source_comparison_summary") or {}
    values = {
        "close_tol": summary.get("close_tolerance_match_rate", 0),
        "volume_tol": summary.get("volume_tolerance_match_rate", 0),
        "amount_tol": summary.get("amount_tolerance_match_rate", 0),
    }
    plt.figure(figsize=(7, 4))
    pd.Series(values).plot(kind="bar")
    plt.ylim(0, 1.05)
    plt.title(f"Source comparison - {_TITLE_SUFFIX}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _write_bundle(output: Path) -> None:
    names = [
        "audit.json",
        "audit.md",
        "data_card.md",
        "manifest_public.json",
        "symbol_coverage.parquet",
        "failed_symbols.parquet",
        "membership_adjustments.parquet",
        "coverage_by_date.png",
        "eligible_count_by_date.png",
        "universe_size_by_date.png",
        "missingness_by_symbol.png",
        "snapshot_churn.png",
        "source_comparison.png",
    ]
    with zipfile.ZipFile(output / "full_snapshot_release_bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            path = output / name
            if path.exists():
                archive.write(path, arcname=name)


def _series_date_dict(series: pd.Series) -> dict[str, int]:
    return {pd.Timestamp(index).strftime("%Y-%m-%d"): int(value) for index, value in series.items()}


def _date_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")
