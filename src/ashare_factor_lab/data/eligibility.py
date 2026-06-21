"""Daily membership and trading eligibility masks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_daily_eligibility(market_panel: pd.DataFrame, membership_daily: pd.DataFrame) -> pd.DataFrame:
    """Build explicit daily masks that separate universe membership from trading ability."""

    market = market_panel.copy()
    universe = membership_daily.copy()
    if "date" in market.columns:
        market["date"] = pd.to_datetime(market["date"], errors="coerce")
    if "date" in universe.columns:
        universe["date"] = pd.to_datetime(universe["date"], errors="coerce")
    if "symbol" in market.columns:
        market["symbol"] = market["symbol"].astype(str).str.zfill(6)
    if "symbol" in universe.columns:
        universe["symbol"] = universe["symbol"].astype(str).str.zfill(6)

    universe_columns = [
        column
        for column in ["date", "symbol", "is_member", "source_snapshot_date", "constituent_source"]
        if column in universe.columns
    ]
    if {"date", "symbol"}.issubset(universe.columns):
        universe = universe.loc[:, universe_columns].drop_duplicates(["date", "symbol"])
    else:
        universe = pd.DataFrame(columns=["date", "symbol", "is_member", "source_snapshot_date", "constituent_source"])

    if {"date", "symbol"}.issubset(market.columns):
        merged = market.merge(universe, on=["date", "symbol"], how="outer", suffixes=("", "_universe"))
    else:
        merged = universe.copy()

    is_member = merged["is_member"] if "is_member" in merged.columns else pd.Series(False, index=merged.index)
    merged["is_member"] = is_member.astype("boolean").fillna(False).astype(bool)
    merged["source_snapshot_date"] = pd.to_datetime(merged.get("source_snapshot_date"), errors="coerce")
    if "constituent_source" not in merged.columns:
        merged["constituent_source"] = pd.NA

    merged["has_valid_quote"] = _has_valid_quote(merged)
    tradestatus = pd.to_numeric(merged.get("tradestatus", pd.Series(np.nan, index=merged.index)), errors="coerce")
    merged["is_market_open_for_symbol"] = tradestatus.eq(1) & merged["has_valid_quote"]
    merged["is_st"] = _is_st(merged.get("is_st", pd.Series(False, index=merged.index)))
    merged["eligible_for_signal"] = (
        merged["is_member"] & merged["is_market_open_for_symbol"] & ~merged["is_st"]
    )
    merged["can_buy_base"] = merged["eligible_for_signal"]
    merged["can_sell_base"] = merged["is_market_open_for_symbol"]
    merged["exclusion_reason"] = _exclusion_reason(merged, tradestatus)

    columns = [
        "date",
        "symbol",
        "is_member",
        "source_snapshot_date",
        "constituent_source",
        "has_valid_quote",
        "is_market_open_for_symbol",
        "is_st",
        "eligible_for_signal",
        "can_buy_base",
        "can_sell_base",
        "exclusion_reason",
    ]
    return merged.loc[:, columns].sort_values(["date", "symbol"]).reset_index(drop=True)


def _has_valid_quote(frame: pd.DataFrame) -> pd.Series:
    required = ["open", "high", "low", "close", "volume", "amount"]
    if not set(required).issubset(frame.columns):
        return pd.Series(False, index=frame.index)
    values = frame.loc[:, required].apply(pd.to_numeric, errors="coerce")
    ohlc = values.loc[:, ["open", "high", "low", "close"]]
    finite_positive_ohlc = pd.DataFrame(
        np.isfinite(ohlc.to_numpy(dtype=float)),
        columns=ohlc.columns,
        index=frame.index,
    ) & (ohlc > 0)
    return finite_positive_ohlc.all(axis=1) & (values["volume"] > 0) & (values["amount"] > 0)


def _is_st(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    text = series.astype("string").str.strip().str.lower()
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.eq(1).fillna(False) | text.isin(["true", "t", "yes", "y", "st"])


def _exclusion_reason(frame: pd.DataFrame, tradestatus: pd.Series) -> pd.Series:
    reason = pd.Series("eligible", index=frame.index, dtype="object")
    reason.loc[~frame["is_member"]] = "not_member"
    reason.loc[frame["is_member"] & tradestatus.ne(1)] = "suspended"
    reason.loc[frame["is_member"] & tradestatus.isna()] = "missing_quote"
    reason.loc[frame["is_member"] & tradestatus.eq(1) & ~frame["has_valid_quote"]] = "invalid_quote"
    reason.loc[frame["is_member"] & frame["has_valid_quote"] & frame["is_st"]] = "st"
    return reason
