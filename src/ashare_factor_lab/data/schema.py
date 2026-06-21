"""Canonical schema for long-format market data panels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "is_tradable",
)

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "industry",
    "market_cap",
    "turnover_rate",
    "is_st",
    "list_date",
    "delist_date",
)

_TRUE_STRINGS = {"true", "t", "1", "yes", "y"}
_FALSE_STRINGS = {"false", "f", "0", "no", "n"}


def canonicalize_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Return a canonical copy of a long-format panel.

    The function normalizes key dtypes and ordering only. It does not fill,
    drop, or repair invalid market data values.
    """

    panel = df.copy(deep=True)

    if "date" in panel.columns:
        panel["date"] = pd.to_datetime(panel["date"], errors="coerce")

    if "symbol" in panel.columns:
        panel["symbol"] = panel["symbol"].astype("string")

    if "is_tradable" in panel.columns:
        panel["is_tradable"] = _coerce_bool_series(panel["is_tradable"])

    if {"date", "symbol"}.issubset(panel.columns):
        panel = panel.sort_values(["date", "symbol"], kind="mergesort")

    return panel.reset_index(drop=True)


def assert_panel_schema(df: pd.DataFrame) -> None:
    """Raise ValueError when a panel violates the shared data contract."""

    from ashare_factor_lab.data.validation import (  # noqa: PLC0415
        ValidationIssue,
        raise_on_errors,
        validate_panel,
    )

    issues = validate_panel(df)

    if "date" in df.columns and str(df["date"].dtype) != "datetime64[ns]":
        issues.append(
            ValidationIssue(
                code="invalid_date_dtype",
                severity="error",
                message="date must use pandas datetime64[ns] dtype",
                row_count=len(df),
            )
        )

    if "symbol" in df.columns and not _series_contains_only_strings(df["symbol"]):
        issues.append(
            ValidationIssue(
                code="invalid_symbol_dtype",
                severity="error",
                message="symbol must contain string values",
                row_count=len(df),
            )
        )

    if "is_tradable" in df.columns and not _series_contains_only_bools(df["is_tradable"]):
        issues.append(
            ValidationIssue(
                code="invalid_is_tradable_dtype",
                severity="error",
                message="is_tradable must contain bool values",
                row_count=len(df),
            )
        )

    raise_on_errors(issues)


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    converted: list[bool | pd._libs.missing.NAType] = []

    for value in series.to_list():
        parsed = _parse_bool_like(value)
        if parsed is _INVALID_BOOL:
            return series.copy()
        converted.append(parsed)

    if any(value is pd.NA for value in converted):
        return pd.Series(converted, index=series.index, dtype="boolean", name=series.name)

    return pd.Series(converted, index=series.index, dtype="bool", name=series.name)


def _series_contains_only_strings(series: pd.Series) -> bool:
    if series.isna().any():
        return False
    return bool(series.map(lambda value: isinstance(value, str)).all())


def _series_contains_only_bools(series: pd.Series) -> bool:
    if is_bool_dtype(series.dtype):
        return not bool(series.isna().any())
    return bool(series.map(lambda value: isinstance(value, (bool, np.bool_))).all())


class _InvalidBool:
    pass


_INVALID_BOOL = _InvalidBool()


def _parse_bool_like(value: Any) -> bool | pd._libs.missing.NAType | _InvalidBool:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and value in (0.0, 1.0):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True
        if normalized in _FALSE_STRINGS:
            return False
    return _INVALID_BOOL
