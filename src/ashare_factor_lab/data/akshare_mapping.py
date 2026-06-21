"""AKShare field normalization for A-share market data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ashare_factor_lab.data.schema import assert_panel_schema, canonicalize_panel

SNAPSHOT_COLUMNS: tuple[str, ...] = (
    "snapshot_date",
    "symbol",
    "name",
    "industry",
    "free_float_market_cap",
    "total_market_cap",
    "index_weight",
)

MARKET_PANEL_COLUMNS: tuple[str, ...] = (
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
    "turnover_rate",
    "is_tradable",
    "source",
)

_SNAPSHOT_ALIASES: dict[str, tuple[str, ...]] = {
    "snapshot_date": ("样本日期", "调整日期", "日期", "dateStr", "生效日期", "纳入日期"),
    "symbol": ("证券代码", "样本代码", "seccode", "成份券代码", "成分券代码", "指数成份代码", "代码"),
    "name": ("证券简称", "样本简称", "secname", "成份券简称", "成分券简称", "简称", "名称"),
    "industry": ("行业", "所属行业", "trade", "证监会行业", "中证行业"),
    "free_float_market_cap": (
        "自由流通市值",
        "自由流通市值(亿元)",
        "流通市值",
        "流通市值(亿元)",
    ),
    "total_market_cap": ("总市值", "总市值(亿元)", "市值", "市值(亿元)"),
    "index_weight": ("权重", "权重(%)", "权重（%）", "weight", "指数权重", "占比"),
}

_PRICE_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("日期", "date"),
    "symbol": ("股票代码", "代码", "symbol"),
    "open": ("开盘", "open"),
    "high": ("最高", "high"),
    "low": ("最低", "low"),
    "close": ("收盘", "close"),
    "volume": ("成交量", "volume"),
    "amount": ("成交额", "amount"),
    "turnover_rate": ("换手率", "turnover_rate"),
}

_BENCHMARK_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("日期", "date"),
    "open": ("开盘", "开盘价", "open"),
    "high": ("最高", "最高价", "high"),
    "low": ("最低", "最低价", "low"),
    "close": ("收盘", "收盘价", "close"),
    "volume": ("成交量", "volume"),
    "amount": ("成交额", "amount"),
}


def normalize_symbol(value: Any) -> str:
    """Normalize an A-share code to six digits."""

    text = "" if pd.isna(value) else str(value).strip()
    if "." in text and text.replace(".", "", 1).isdigit():
        text = text.split(".", maxsplit=1)[0]
    digits = "".join(character for character in text if character.isdigit())
    if len(digits) >= 6:
        return digits[-6:]
    return digits.zfill(6)


def normalize_cni_index_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize AKShare CNI historical constituent snapshots."""

    if df.empty:
        raise ValueError("empty_universe_snapshot")

    result = pd.DataFrame(index=df.index)
    for target, aliases in _SNAPSHOT_ALIASES.items():
        source = _find_column(df, aliases)
        if source is None:
            result[target] = np.nan
        else:
            result[target] = df[source]

    if result["snapshot_date"].isna().all() or result["symbol"].isna().all():
        raise ValueError("missing_universe_required_columns")

    result["snapshot_date"] = pd.to_datetime(result["snapshot_date"], errors="coerce")
    result["symbol"] = result["symbol"].map(normalize_symbol).astype("string")
    result["name"] = result["name"].astype("string")
    result["industry"] = result["industry"].astype("string")

    for column in ("free_float_market_cap", "total_market_cap"):
        source = _find_column(df, _SNAPSHOT_ALIASES[column])
        result[column] = _market_cap_to_yuan(result[column], source or "")

    result["index_weight"] = _weight_to_decimal(result["index_weight"])

    result = result.loc[result["snapshot_date"].notna() & result["symbol"].notna()].copy()
    duplicate_count = int(result.duplicated(["snapshot_date", "symbol"], keep=False).sum())
    if duplicate_count:
        raise ValueError(f"duplicate_snapshot_symbol: {duplicate_count} rows")

    return result.loc[:, SNAPSHOT_COLUMNS].sort_values(["snapshot_date", "symbol"]).reset_index(drop=True)


def normalize_stock_hist_raw(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalize unadjusted AKShare stock daily history."""

    if df.empty:
        raise ValueError(f"empty_stock_hist_raw: {symbol}")

    mapped = _map_price_columns(df, symbol=symbol)
    mapped["volume"] = pd.to_numeric(mapped["volume"], errors="coerce") * 100
    mapped["amount"] = pd.to_numeric(mapped["amount"], errors="coerce")
    mapped["turnover_rate"] = _turnover_to_decimal(mapped["turnover_rate"])
    mapped["is_tradable"] = _tradable_mask(mapped)
    mapped["source"] = "akshare"

    mapped = canonicalize_panel(mapped)
    _raise_on_duplicate_prices(mapped)
    assert_panel_schema(mapped)
    return mapped


def merge_raw_and_hfq_prices(
    raw: pd.DataFrame,
    hfq: pd.DataFrame,
    symbol: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Merge unadjusted prices with hfq adjusted prices without overwriting raw prices."""

    if hfq.empty:
        raise ValueError(f"empty_stock_hist_hfq: {symbol}")

    adjusted = _normalize_stock_hist_hfq(hfq, symbol=symbol)
    raw_keys = raw.loc[:, ["date", "symbol"]].drop_duplicates()
    adjusted_keys = adjusted.loc[:, ["date", "symbol"]].drop_duplicates()
    mismatch = raw_keys.merge(
        adjusted_keys,
        on=["date", "symbol"],
        how="outer",
        indicator=True,
    )
    mismatch_count = int(mismatch["_merge"].ne("both").sum())

    merged = raw.merge(adjusted, on=["date", "symbol"], how="left", validate="one_to_one")
    ordered_columns = [column for column in MARKET_PANEL_COLUMNS if column in merged.columns]
    extras = [column for column in merged.columns if column not in ordered_columns]
    merged = canonicalize_panel(merged.loc[:, ordered_columns + extras])
    assert_panel_schema(merged)
    return merged, {"raw_hfq_date_mismatch_count": mismatch_count}


def normalize_benchmark_index(
    df: pd.DataFrame,
    symbol: str,
) -> pd.DataFrame:
    """Normalize AKShare index benchmark history."""

    if df.empty:
        raise ValueError(f"empty_benchmark: {symbol}")

    result = pd.DataFrame(index=df.index)
    for target, aliases in _BENCHMARK_ALIASES.items():
        source = _find_column(df, aliases)
        if source is None:
            if target in {"volume", "amount"}:
                result[target] = np.nan
            else:
                raise ValueError(f"missing_benchmark_column: {target}")
        else:
            result[target] = df[source]

    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    result["symbol"] = symbol
    for column in ("open", "high", "low", "close", "volume", "amount"):
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result = result.loc[result["date"].notna()].copy()
    return result.sort_values("date").reset_index(drop=True)


def _normalize_stock_hist_hfq(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    mapped = _map_price_columns(df, symbol=symbol)
    adjusted = mapped.rename(
        columns={
            "open": "adj_open",
            "high": "adj_high",
            "low": "adj_low",
            "close": "adj_close",
        }
    )
    adjusted = adjusted.loc[:, ["date", "symbol", "adj_open", "adj_high", "adj_low", "adj_close"]]
    adjusted = canonicalize_panel(adjusted)
    duplicate_count = int(adjusted.duplicated(["date", "symbol"], keep=False).sum())
    if duplicate_count:
        raise ValueError(f"duplicate_date_symbol: {duplicate_count} rows")
    return adjusted


def _map_price_columns(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    result = pd.DataFrame(index=df.index)
    missing: list[str] = []
    for target, aliases in _PRICE_ALIASES.items():
        source = _find_column(df, aliases)
        if source is None:
            if target == "symbol":
                result[target] = symbol
            elif target == "turnover_rate":
                result[target] = np.nan
            else:
                missing.append(target)
        else:
            result[target] = df[source]

    if missing:
        raise ValueError(f"missing_price_columns: {', '.join(missing)}")

    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    result["symbol"] = result["symbol"].map(normalize_symbol)
    result.loc[:, "symbol"] = normalize_symbol(symbol)

    for column in ("open", "high", "low", "close"):
        result[column] = pd.to_numeric(result[column], errors="coerce")

    return result


def _raise_on_duplicate_prices(df: pd.DataFrame) -> None:
    duplicate_count = int(df.duplicated(["date", "symbol"], keep=False).sum())
    if duplicate_count:
        raise ValueError(f"duplicate_date_symbol: {duplicate_count} rows")


def _find_column(df: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
    normalized = {_normalize_column_name(column): column for column in df.columns}
    for alias in aliases:
        key = _normalize_column_name(alias)
        if key in normalized:
            return normalized[key]
    return None


def _normalize_column_name(value: Any) -> str:
    return (
        str(value)
        .strip()
        .replace(" ", "")
        .replace("_", "")
        .replace("（", "(")
        .replace("）", ")")
        .lower()
    )


def _market_cap_to_yuan(series: pd.Series, source_column: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if "亿元" in source_column or "亿" in source_column:
        return numeric * 100_000_000.0
    finite = numeric[np.isfinite(numeric)]
    if not finite.empty and finite.median() < 10_000_000:
        return numeric * 100_000_000.0
    return numeric


def _weight_to_decimal(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    finite = numeric[np.isfinite(numeric)]
    if not finite.empty and finite.max() > 1.0:
        return numeric / 100.0
    return numeric


def _turnover_to_decimal(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    finite = numeric[np.isfinite(numeric)]
    if not finite.empty and finite.max() > 1.0:
        return numeric / 100.0
    return numeric


def _tradable_mask(df: pd.DataFrame) -> pd.Series:
    ohlc = df.loc[:, ["open", "high", "low", "close"]]
    finite_positive = pd.DataFrame(
        np.isfinite(ohlc.to_numpy(dtype=float)),
        columns=ohlc.columns,
        index=df.index,
    ) & (ohlc > 0)
    return (
        finite_positive.all(axis=1)
        & (pd.to_numeric(df["volume"], errors="coerce") > 0)
        & (pd.to_numeric(df["amount"], errors="coerce") > 0)
    )
