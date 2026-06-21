"""Baostock field normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_factor_lab.data.schema import canonicalize_panel


def baostock_code_to_symbol(code: str) -> str:
    return str(code).split(".")[-1].zfill(6)


def symbol_to_baostock_code(symbol: str) -> str:
    symbol = str(symbol).zfill(6)
    prefix = "sh" if symbol.startswith(("5", "6", "9")) else "sz"
    return f"{prefix}.{symbol}"


def normalize_baostock_history(df: pd.DataFrame, adjusted: bool) -> pd.DataFrame:
    if df.empty:
        raise ValueError("empty_baostock_history")
    result = pd.DataFrame()
    result["date"] = pd.to_datetime(df["date"], errors="coerce")
    result["symbol"] = df["code"].map(baostock_code_to_symbol)

    price_names = {
        "open": "adj_open" if adjusted else "open",
        "high": "adj_high" if adjusted else "high",
        "low": "adj_low" if adjusted else "low",
        "close": "adj_close" if adjusted else "close",
    }
    for source, target in price_names.items():
        result[target] = _num(df[source])

    if adjusted:
        return canonicalize_panel(result)

    result["preclose"] = _num(df.get("preclose", pd.Series(index=df.index, dtype=object)))
    result["volume"] = _num(df["volume"])
    result["amount"] = _num(df["amount"])
    result["turnover_rate"] = _percent_to_decimal(_num(df.get("turn", pd.Series(index=df.index, dtype=object))))
    result["tradestatus"] = _num(df.get("tradestatus", pd.Series(index=df.index, dtype=object)))
    result["is_st"] = _num(df.get("isST", pd.Series(index=df.index, dtype=object)))
    result["pct_change"] = _percent_to_decimal(_num(df.get("pctChg", pd.Series(index=df.index, dtype=object))))
    result["pe_ttm"] = _num(df.get("peTTM", pd.Series(index=df.index, dtype=object)))
    result["pb_mrq"] = _num(df.get("pbMRQ", pd.Series(index=df.index, dtype=object)))
    result["ps_ttm"] = _num(df.get("psTTM", pd.Series(index=df.index, dtype=object)))
    result["pcf_ncf_ttm"] = _num(df.get("pcfNcfTTM", pd.Series(index=df.index, dtype=object)))
    result = normalize_baostock_nontrading_amounts(result)
    result["is_tradable"] = _is_tradable(result)
    result["source"] = "baostock"
    return canonicalize_panel(result)


def merge_baostock_raw_adjusted(raw: pd.DataFrame, adjusted: pd.DataFrame) -> pd.DataFrame:
    duplicate_raw = int(raw.duplicated(["date", "symbol"], keep=False).sum())
    duplicate_adjusted = int(adjusted.duplicated(["date", "symbol"], keep=False).sum())
    if duplicate_raw or duplicate_adjusted:
        raise ValueError(f"duplicate_date_symbol: raw={duplicate_raw}, adjusted={duplicate_adjusted}")
    merged = raw.merge(adjusted, on=["date", "symbol"], how="left", validate="one_to_one")
    columns = [
        "date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "preclose",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "volume",
        "amount",
        "turnover_rate",
        "tradestatus",
        "is_st",
        "pct_change",
        "pe_ttm",
        "pb_mrq",
        "ps_ttm",
        "pcf_ncf_ttm",
        "is_tradable",
        "source",
    ]
    return canonicalize_panel(merged.loc[:, [column for column in columns if column in merged.columns]])


def normalize_baostock_nontrading_amounts(panel: pd.DataFrame) -> pd.DataFrame:
    """Represent Baostock empty volume/amount on non-trading rows as zero."""

    result = panel.copy()
    if not {"tradestatus", "volume", "amount"}.issubset(result.columns):
        return result
    tradestatus = pd.to_numeric(result["tradestatus"], errors="coerce")
    nontrading = tradestatus.ne(1)
    result.loc[nontrading & result["volume"].isna(), "volume"] = 0.0
    result.loc[nontrading & result["amount"].isna(), "amount"] = 0.0
    return result


def _num(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").replace("", pd.NA)
    return pd.to_numeric(cleaned, errors="coerce")


def _percent_to_decimal(series: pd.Series) -> pd.Series:
    finite = series[np.isfinite(series)]
    if not finite.empty and finite.abs().max() > 1:
        return series / 100.0
    return series


def _is_tradable(df: pd.DataFrame) -> pd.Series:
    ohlc = df.loc[:, ["open", "high", "low", "close"]]
    finite_positive = pd.DataFrame(
        np.isfinite(ohlc.to_numpy(dtype=float)),
        columns=ohlc.columns,
        index=df.index,
    ) & (ohlc > 0)
    return (
        (df["tradestatus"] == 1)
        & (df["is_st"] == 0)
        & finite_positive.all(axis=1)
        & (df["volume"] > 0)
        & (df["amount"] > 0)
    )
