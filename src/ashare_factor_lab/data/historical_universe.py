"""Build and audit the 2014-2025 Baostock HS300 + CSI500 dynamic universe."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

from ashare_factor_lab.data.baostock_mapping import baostock_code_to_symbol, symbol_to_baostock_code
from ashare_factor_lab.data.baostock_universe import (
    build_baostock_union_snapshots,
    expand_baostock_membership,
    month_end_trading_dates,
)
from ashare_factor_lab.data.manifest import write_json
from ashare_factor_lab.data.providers.baostock_provider import BaostockProvider

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_TITLE_SUFFIX = "Real A-share public data; not an execution-grade vendor feed"


def build_historical_universe_dataset(
    provider: BaostockProvider,
    start_date: str,
    end_date: str,
    output_dir: Path,
) -> dict[str, Any]:
    output = Path(output_dir)
    artifact_dir = Path("artifacts") / "historical_universe_audit"
    output.mkdir(parents=True, exist_ok=True)
    snapshots_path = output / "snapshots.parquet"
    membership_path = output / "membership_daily.parquet"
    stock_basic_path = output / "stock_basic.parquet"
    if snapshots_path.exists() and membership_path.exists() and stock_basic_path.exists():
        snapshots = pd.read_parquet(snapshots_path)
        membership_daily = pd.read_parquet(membership_path)
        stock_basic = pd.read_parquet(stock_basic_path)
        if not snapshots.empty and not membership_daily.empty and not stock_basic.empty:
            clipped, clipped_count = clip_membership_after_outdate(membership_daily, stock_basic)
            if clipped_count:
                membership_daily = clipped
                membership_daily.to_parquet(membership_path, index=False)
            audit = audit_historical_universe(
                snapshots=snapshots,
                membership_daily=membership_daily,
                stock_basic=stock_basic,
                output_dir=artifact_dir,
                extra_warnings=[
                    {
                        "code": "membership_clipped_after_outdate",
                        "message": "Cached membership rows after Baostock outDate were clipped",
                        "row_count": clipped_count,
                    }
                ]
                if clipped_count
                else None,
            )
            failures = json.loads((output / "snapshot_failures.json").read_text(encoding="utf-8")) if (output / "snapshot_failures.json").exists() else []
            return {
                "snapshots": snapshots,
                "membership_daily": membership_daily,
                "stock_basic": stock_basic,
                "failures": failures,
                "audit": audit,
                "output": output,
                "artifact_output": artifact_dir,
            }
    with provider.session():
        calendar_start = (pd.to_datetime(start_date) - pd.DateOffset(months=2)).strftime("%Y%m%d")
        trade_dates = provider.trade_dates(calendar_start, end_date)
        trading_calendar = pd.DatetimeIndex(
            pd.to_datetime(
                trade_dates.loc[trade_dates["is_trading_day"].astype(str).eq("1"), "calendar_date"],
                errors="coerce",
            ).dropna()
        )
        snapshot_dates = month_end_trading_dates(trade_dates)
        snapshots, warnings, failures = _build_snapshots_with_failures(provider, snapshot_dates)
        stock_basic = provider.stock_basic()

    membership_daily, membership_warnings = expand_baostock_membership(
        snapshots,
        trading_calendar,
        start_date=start_date,
        end_date=end_date,
    )
    membership_daily, clipped_count = clip_membership_after_outdate(membership_daily, stock_basic)
    if clipped_count:
        membership_warnings.append(
            {
                "code": "membership_clipped_after_outdate",
                "message": "Membership rows after Baostock outDate were clipped",
                "row_count": clipped_count,
            }
        )
    snapshots.to_parquet(output / "snapshots.parquet", index=False)
    membership_daily.to_parquet(output / "membership_daily.parquet", index=False)
    write_json(output / "snapshot_failures.json", failures)
    stock_basic.to_parquet(output / "stock_basic.parquet", index=False)
    audit = audit_historical_universe(
        snapshots=snapshots,
        membership_daily=membership_daily,
        stock_basic=stock_basic,
        output_dir=artifact_dir,
        extra_warnings=warnings + membership_warnings,
    )
    return {
        "snapshots": snapshots,
        "membership_daily": membership_daily,
        "stock_basic": stock_basic,
        "failures": failures,
        "audit": audit,
        "output": output,
        "artifact_output": artifact_dir,
    }


def clip_membership_after_outdate(
    membership_daily: pd.DataFrame,
    stock_basic: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    if membership_daily.empty or stock_basic.empty or "code" not in stock_basic.columns:
        return membership_daily, 0
    membership = membership_daily.copy()
    membership["date"] = pd.to_datetime(membership["date"], errors="coerce")
    membership["symbol"] = membership["symbol"].astype(str).str.zfill(6)
    basic = _prepare_stock_basic(stock_basic)
    merged = membership.loc[:, ["date", "symbol"]].merge(
        basic.loc[:, ["symbol", "outDate"]],
        on="symbol",
        how="left",
    )
    after_outdate = merged["outDate"].notna() & (merged["date"] > merged["outDate"])
    clipped = membership.loc[~after_outdate.to_numpy()].copy().reset_index(drop=True)
    return clipped, int(after_outdate.sum())


def audit_historical_universe(
    snapshots: pd.DataFrame,
    membership_daily: pd.DataFrame,
    stock_basic: pd.DataFrame,
    output_dir: Path | None = None,
    extra_warnings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    snaps = snapshots.copy()
    membership = membership_daily.copy()
    if "snapshot_date" in snaps.columns:
        snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"], errors="coerce")
    if "date" in membership.columns:
        membership["date"] = pd.to_datetime(membership["date"], errors="coerce")
    if "symbol" in snaps.columns:
        snaps["symbol"] = snaps["symbol"].astype(str).str.zfill(6)
    if "symbol" in membership.columns:
        membership["symbol"] = membership["symbol"].astype(str).str.zfill(6)

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = list(extra_warnings or [])
    duplicate_snapshot_rows = (
        int(snaps.duplicated(["snapshot_date", "symbol"], keep=False).sum())
        if {"snapshot_date", "symbol"}.issubset(snaps.columns)
        else 0
    )
    if duplicate_snapshot_rows:
        errors.append(
            {
                "code": "duplicate_snapshot_symbol",
                "message": "snapshot_date-symbol rows must be unique",
                "row_count": duplicate_snapshot_rows,
            }
        )

    monthly_size = _monthly_size(snaps)
    if not monthly_size.empty and int((monthly_size == 0).sum()):
        errors.append({"code": "empty_monthly_universe", "message": "A monthly universe snapshot is empty", "row_count": 0})
    if snaps.empty:
        errors.append({"code": "empty_historical_universe", "message": "No historical universe snapshots", "row_count": 0})

    snapshot_hashes = _snapshot_hashes(snaps)
    unique_hash_count = int(snapshot_hashes["snapshot_hash"].nunique()) if not snapshot_hashes.empty else 0
    if len(snapshot_hashes) > 1 and unique_hash_count == 1:
        errors.append(
            {
                "code": "all_snapshot_hashes_identical",
                "message": "All monthly snapshots have the same constituent hash",
                "row_count": int(len(snapshot_hashes)),
            }
        )

    additions_removals = _additions_removals(snaps)
    constituent_lifetimes = _constituent_lifetimes(membership)
    basic_metrics, basic_errors = _stock_basic_checks(membership, stock_basic)
    errors.extend(basic_errors)
    warnings.extend(_size_and_churn_warnings(monthly_size, additions_removals))

    metrics = {
        "snapshot_count": int(snaps["snapshot_date"].nunique()) if "snapshot_date" in snaps.columns else 0,
        "unique_snapshot_hash_count": unique_hash_count,
        "duplicate_snapshot_symbol_rows": duplicate_snapshot_rows,
        "monthly_universe_size": _series_to_date_dict(monthly_size),
        "all_historical_symbol_count": int(snaps["symbol"].nunique()) if "symbol" in snaps.columns else 0,
        "membership_row_count": int(len(membership)),
        "first_membership_date": _date_or_none(membership["date"].min()) if not membership.empty else None,
        "last_membership_date": _date_or_none(membership["date"].max()) if not membership.empty else None,
        "ipo_pre_membership_count": basic_metrics["ipo_pre_membership_count"],
        "post_delist_membership_count": basic_metrics["post_delist_membership_count"],
        "non_common_stock_member_count": basic_metrics["non_common_stock_member_count"],
        "snapshot_jaccard_min": float(additions_removals["jaccard"].min()) if not additions_removals.empty else None,
        "snapshot_jaccard_median": float(additions_removals["jaccard"].median()) if not additions_removals.empty else None,
        "max_consecutive_identical_hashes": _max_consecutive_equal(snapshot_hashes["snapshot_hash"].tolist())
        if not snapshot_hashes.empty
        else 0,
    }
    result = {
        "metrics": metrics,
        "errors": errors,
        "warnings": warnings,
        "error_count": len(errors),
        "warning_count": len(warnings),
    }
    if output_dir is not None:
        _write_audit_outputs(
            result,
            output_dir=Path(output_dir),
            monthly_size=monthly_size,
            additions_removals=additions_removals,
            snapshot_hashes=snapshot_hashes,
            constituent_lifetimes=constituent_lifetimes,
        )
    return result


def _build_snapshots_with_failures(
    provider: BaostockProvider,
    snapshot_dates: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    frames: list[pd.DataFrame] = []
    warnings: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for date in snapshot_dates:
        try:
            frame, frame_warnings = build_baostock_union_snapshots(
                pd.DatetimeIndex([date]),
                provider.hs300_stocks,
                provider.zz500_stocks,
                provider.stock_industry,
            )
            warnings.extend(frame_warnings)
            if frame.empty:
                failures.append({"snapshot_date": pd.Timestamp(date).strftime("%Y-%m-%d"), "error": "empty_snapshot"})
            else:
                frames.append(frame)
        except Exception as exc:
            failures.append({"snapshot_date": pd.Timestamp(date).strftime("%Y-%m-%d"), "error": str(exc)})
    if not frames:
        return pd.DataFrame(
            columns=["snapshot_date", "symbol", "name", "universe", "constituent_source", "industry", "source"]
        ), warnings, failures
    return pd.concat(frames, ignore_index=True).sort_values(["snapshot_date", "symbol"]).reset_index(drop=True), warnings, failures


def _monthly_size(snaps: pd.DataFrame) -> pd.Series:
    if not {"snapshot_date", "symbol"}.issubset(snaps.columns):
        return pd.Series(dtype=int)
    return snaps.groupby("snapshot_date")["symbol"].nunique().sort_index()


def _snapshot_hashes(snaps: pd.DataFrame) -> pd.DataFrame:
    if snaps.empty or not {"snapshot_date", "symbol"}.issubset(snaps.columns):
        return pd.DataFrame(columns=["snapshot_date", "symbol_count", "snapshot_hash"])
    records: list[dict[str, Any]] = []
    for date, group in snaps.groupby("snapshot_date", sort=True):
        tokens = sorted(group["symbol"].astype(str).str.zfill(6).tolist())
        digest = hashlib.sha256("|".join(tokens).encode("utf-8")).hexdigest()
        records.append({"snapshot_date": pd.Timestamp(date), "symbol_count": len(tokens), "snapshot_hash": digest})
    return pd.DataFrame.from_records(records)


def _additions_removals(snaps: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    previous_symbols: set[str] | None = None
    for date, group in snaps.groupby("snapshot_date", sort=True):
        current = set(group["symbol"].astype(str).str.zfill(6).tolist())
        if previous_symbols is not None:
            union = previous_symbols | current
            intersection = previous_symbols & current
            records.append(
                {
                    "snapshot_date": pd.Timestamp(date),
                    "additions": len(current - previous_symbols),
                    "removals": len(previous_symbols - current),
                    "jaccard": len(intersection) / len(union) if union else 0.0,
                }
            )
        previous_symbols = current
    return pd.DataFrame.from_records(records, columns=["snapshot_date", "additions", "removals", "jaccard"])


def _constituent_lifetimes(membership: pd.DataFrame) -> pd.DataFrame:
    if membership.empty or not {"symbol", "date"}.issubset(membership.columns):
        return pd.DataFrame(columns=["symbol", "first_date", "last_date", "member_days"])
    grouped = membership.groupby("symbol")["date"]
    return pd.DataFrame(
        {
            "symbol": grouped.min().index.astype(str),
            "first_date": grouped.min().values,
            "last_date": grouped.max().values,
            "member_days": grouped.size().values,
        }
    )


def _stock_basic_checks(membership: pd.DataFrame, stock_basic: pd.DataFrame) -> tuple[dict[str, int], list[dict[str, Any]]]:
    metrics = {
        "ipo_pre_membership_count": 0,
        "post_delist_membership_count": 0,
        "non_common_stock_member_count": 0,
    }
    errors: list[dict[str, Any]] = []
    if membership.empty or stock_basic.empty or "code" not in stock_basic.columns:
        return metrics, errors
    basic = _prepare_stock_basic(stock_basic)
    merged = membership.loc[:, ["date", "symbol"]].merge(basic, on="symbol", how="left")

    before_ipo = merged["ipoDate"].notna() & (merged["date"] < merged["ipoDate"])
    metrics["ipo_pre_membership_count"] = int(before_ipo.sum())
    if metrics["ipo_pre_membership_count"]:
        errors.append(
            {
                "code": "membership_before_ipo",
                "message": "A symbol is a universe member before ipoDate",
                "row_count": metrics["ipo_pre_membership_count"],
            }
        )

    after_delist = merged["outDate"].notna() & (merged["date"] > merged["outDate"])
    metrics["post_delist_membership_count"] = int(after_delist.sum())
    if metrics["post_delist_membership_count"]:
        errors.append(
            {
                "code": "membership_after_delist",
                "message": "A symbol remains a universe member after outDate",
                "row_count": metrics["post_delist_membership_count"],
            }
        )

    if "type" in merged.columns:
        non_stock = merged["type"].astype("string").notna() & ~merged["type"].astype("string").isin(["1"])
        metrics["non_common_stock_member_count"] = int(non_stock.sum())
        if metrics["non_common_stock_member_count"]:
            errors.append(
                {
                    "code": "non_common_stock_member",
                    "message": "Non-common-stock Baostock type appears in membership",
                    "row_count": metrics["non_common_stock_member_count"],
                }
            )
    return metrics, errors


def _prepare_stock_basic(stock_basic: pd.DataFrame) -> pd.DataFrame:
    basic = stock_basic.copy()
    basic["symbol"] = basic["code"].map(baostock_code_to_symbol)
    basic["expected_code"] = basic["symbol"].map(symbol_to_baostock_code)
    basic["prefix_match"] = basic["code"].astype(str).eq(basic["expected_code"])
    basic["ipoDate"] = pd.to_datetime(basic.get("ipoDate"), errors="coerce")
    basic["outDate"] = pd.to_datetime(basic.get("outDate"), errors="coerce")
    return basic.sort_values(["symbol", "prefix_match"], ascending=[True, False]).drop_duplicates("symbol")


def _size_and_churn_warnings(monthly_size: pd.Series, additions_removals: pd.DataFrame) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    if not monthly_size.empty:
        odd_size = monthly_size[(monthly_size < 650) | (monthly_size > 950)]
        if not odd_size.empty:
            warnings.append(
                {
                    "code": "universe_size_away_from_800",
                    "message": "Some monthly HS300+CSI500 union sizes are far from 800",
                    "row_count": int(len(odd_size)),
                }
            )
    if not additions_removals.empty:
        high_churn = additions_removals.loc[
            (additions_removals["additions"] + additions_removals["removals"]) > 250
        ]
        if not high_churn.empty:
            warnings.append(
                {
                    "code": "extreme_monthly_churn",
                    "message": "Some adjacent snapshots have extreme additions/removals",
                    "row_count": int(len(high_churn)),
                }
            )
    return warnings


def _max_consecutive_equal(values: list[str]) -> int:
    best = 0
    current = 0
    previous = None
    for value in values:
        if value == previous:
            current += 1
        else:
            current = 1
            previous = value
        best = max(best, current)
    return best


def _write_audit_outputs(
    result: dict[str, Any],
    output_dir: Path,
    monthly_size: pd.Series,
    additions_removals: pd.DataFrame,
    snapshot_hashes: pd.DataFrame,
    constituent_lifetimes: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "audit.json", result)
    (output_dir / "audit.md").write_text(_audit_md(result), encoding="utf-8")
    snapshot_hashes.to_parquet(output_dir / "snapshot_hashes.parquet", index=False)
    constituent_lifetimes.to_parquet(output_dir / "constituent_lifetimes.parquet", index=False)
    _plot_series(monthly_size, output_dir / "universe_size_by_month.png", f"Universe size by month - {_TITLE_SUFFIX}")
    _plot_additions_removals(additions_removals, output_dir / "additions_removals_by_month.png")
    _plot_series(
        additions_removals.set_index("snapshot_date")["jaccard"] if not additions_removals.empty else pd.Series(dtype=float),
        output_dir / "snapshot_jaccard.png",
        f"Adjacent snapshot Jaccard - {_TITLE_SUFFIX}",
    )


def _audit_md(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    return "\n".join(
        [
            "# Historical Universe Audit",
            "",
            _TITLE_SUFFIX,
            "",
            f"- Snapshots: {metrics['snapshot_count']}",
            f"- Unique snapshot hashes: {metrics['unique_snapshot_hash_count']}",
            f"- Historical symbols: {metrics['all_historical_symbol_count']}",
            f"- IPO-before-membership rows: {metrics['ipo_pre_membership_count']}",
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


def _plot_series(series: pd.Series, path: Path, title: str) -> None:
    plt.figure(figsize=(10, 5))
    if not series.empty:
        series.sort_index().plot()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_additions_removals(frame: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(10, 5))
    if not frame.empty:
        indexed = frame.set_index("snapshot_date").loc[:, ["additions", "removals"]]
        indexed.plot(ax=plt.gca())
    plt.title(f"Additions and removals by month - {_TITLE_SUFFIX}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _series_to_date_dict(series: pd.Series) -> dict[str, int]:
    return {pd.Timestamp(index).strftime("%Y-%m-%d"): int(value) for index, value in series.items()}


def _date_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")
