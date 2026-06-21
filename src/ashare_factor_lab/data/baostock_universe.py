"""Baostock HS300 + CSI500 universe construction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from ashare_factor_lab.data.baostock_mapping import baostock_code_to_symbol


def month_end_trading_dates(trade_dates: pd.DataFrame) -> pd.DatetimeIndex:
    date_col = "calendar_date" if "calendar_date" in trade_dates.columns else "date"
    trading = trade_dates.loc[trade_dates["is_trading_day"].astype(str).eq("1")].copy()
    dates = pd.to_datetime(trading[date_col], errors="coerce").dropna()
    if dates.empty:
        return pd.DatetimeIndex([])
    frame = pd.DataFrame({"date": dates})
    frame["month"] = frame["date"].dt.to_period("M")
    by_month = frame.groupby("month")["date"].max()
    return pd.DatetimeIndex(by_month.sort_values().tolist())


def build_baostock_union_snapshots(
    snapshot_dates: pd.DatetimeIndex,
    hs300_loader: Callable[[str], pd.DataFrame],
    csi500_loader: Callable[[str], pd.DataFrame],
    industry_loader: Callable[[str], pd.DataFrame],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    previous_count: int | None = None
    for date in snapshot_dates:
        date_text = pd.Timestamp(date).strftime("%Y-%m-%d")
        hs300 = _normalize_constituents(hs300_loader(date_text), "hs300")
        csi500 = _normalize_constituents(csi500_loader(date_text), "csi500")
        industry = _normalize_industry(industry_loader(date_text))
        combined = pd.concat([hs300, csi500], ignore_index=True)
        grouped = combined.groupby(["symbol", "name"], dropna=False)["constituent_source"].agg(_combine_source)
        snapshot = grouped.reset_index()
        snapshot["snapshot_date"] = pd.Timestamp(date)
        snapshot["universe"] = "hs300_csi500_union"
        snapshot["source"] = "baostock"
        snapshot = snapshot.merge(industry, on="symbol", how="left")
        for row in snapshot.sort_values("symbol").to_dict(orient="records"):
            records.append(row)
        current_count = len(snapshot)
        if previous_count is not None and previous_count > 0 and abs(current_count - previous_count) / previous_count > 0.2:
            warnings.append(
                {
                    "code": "universe_size_jump",
                    "snapshot_date": date_text,
                    "previous_count": previous_count,
                    "current_count": current_count,
                }
            )
        previous_count = current_count
    if not records:
        return _empty_snapshots(), warnings
    frame = pd.DataFrame.from_records(records)
    return frame.loc[
        :,
        ["snapshot_date", "symbol", "name", "universe", "constituent_source", "industry", "source"],
    ].reset_index(drop=True), warnings


def expand_baostock_membership(
    snapshots: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    warnings: list[dict[str, Any]] = []
    if snapshots.empty:
        return _empty_membership(), warnings
    calendar = pd.DatetimeIndex(pd.to_datetime(trading_calendar)).dropna().unique().sort_values()
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    calendar = calendar[(calendar >= start) & (calendar <= end)]
    all_calendar = pd.DatetimeIndex(pd.to_datetime(trading_calendar)).dropna().unique().sort_values()
    rows: list[pd.DataFrame] = []
    groups = [(pd.Timestamp(date), group.copy()) for date, group in snapshots.groupby("snapshot_date", sort=True)]
    for index, (snapshot_date, group) in enumerate(groups):
        effective = _next_trading_day(snapshot_date, all_calendar)
        if effective is None:
            continue
        next_effective = _next_trading_day(groups[index + 1][0], all_calendar) if index + 1 < len(groups) else None
        active_dates = calendar[calendar >= effective]
        if next_effective is not None:
            active_dates = active_dates[active_dates < next_effective]
        if active_dates.empty:
            continue
        for date in active_dates:
            daily = group.copy()
            daily.insert(0, "date", pd.Timestamp(date))
            daily["is_member"] = True
            daily["source_snapshot_date"] = snapshot_date
            rows.append(daily)
    if not rows:
        return _empty_membership(), warnings
    result = pd.concat(rows, ignore_index=True)
    return result.loc[
        :,
        [
            "date",
            "symbol",
            "is_member",
            "source_snapshot_date",
            "universe",
            "constituent_source",
            "industry",
            "source",
        ],
    ].sort_values(["date", "symbol"]).reset_index(drop=True), warnings


def _normalize_constituents(df: pd.DataFrame, source: str) -> pd.DataFrame:
    code_col = "code"
    name_col = "code_name" if "code_name" in df.columns else "name"
    result = pd.DataFrame()
    result["symbol"] = df[code_col].map(baostock_code_to_symbol)
    result["name"] = df[name_col].astype(str)
    result["constituent_source"] = source
    return result


def _normalize_industry(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "code" not in df.columns:
        return pd.DataFrame({"symbol": pd.Series(dtype=str), "industry": pd.Series(dtype=str)})
    industry_col = "industry" if "industry" in df.columns else "industryClassification"
    result = pd.DataFrame()
    result["symbol"] = df["code"].map(baostock_code_to_symbol)
    result["industry"] = df[industry_col].astype(str) if industry_col in df.columns else pd.NA
    return result.drop_duplicates("symbol")


def _combine_source(values: pd.Series) -> str:
    unique = set(values)
    if {"hs300", "csi500"}.issubset(unique):
        return "both"
    return sorted(unique)[0]


def _next_trading_day(snapshot_date: pd.Timestamp, calendar: pd.DatetimeIndex) -> pd.Timestamp | None:
    future = calendar[calendar > snapshot_date]
    if future.empty:
        return None
    return pd.Timestamp(future[0])


def _empty_snapshots() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["snapshot_date", "symbol", "name", "universe", "constituent_source", "industry", "source"]
    )


def _empty_membership() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "date",
            "symbol",
            "is_member",
            "source_snapshot_date",
            "universe",
            "constituent_source",
            "industry",
            "source",
        ]
    )
