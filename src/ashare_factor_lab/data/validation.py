"""Explicit validation reports for market data panels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from ashare_factor_lab.data.schema import REQUIRED_COLUMNS

_OHLC_COLUMNS = ("open", "high", "low", "close")


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    severity: str
    message: str
    row_count: int


def validate_panel(df: pd.DataFrame) -> list[ValidationIssue]:
    """Return all detected validation issues without modifying the input."""

    issues: list[ValidationIssue] = []
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        issues.append(
            ValidationIssue(
                code="missing_required_columns",
                severity="error",
                message=f"Missing required columns: {', '.join(missing)}",
                row_count=0,
            )
        )

    if {"date", "symbol"}.issubset(df.columns):
        duplicate_count = int(df.duplicated(["date", "symbol"], keep=False).sum())
        if duplicate_count:
            issues.append(
                ValidationIssue(
                    code="duplicate_date_symbol",
                    severity="error",
                    message="Each (date, symbol) pair must be unique",
                    row_count=duplicate_count,
                )
            )

        empty_count = int((_empty_date_mask(df["date"]) | _empty_symbol_mask(df["symbol"])).sum())
        if empty_count:
            issues.append(
                ValidationIssue(
                    code="empty_date_or_symbol",
                    severity="error",
                    message="date and symbol cannot be empty",
                    row_count=empty_count,
                )
            )

        issues.extend(_date_order_issues(df))

    if all(column in df.columns for column in _OHLC_COLUMNS):
        issues.extend(_ohlc_issues(df))

    if "volume" in df.columns:
        invalid_volume_count = int(_invalid_nonnegative_numeric_mask(df["volume"]).sum())
        if invalid_volume_count:
            issues.append(
                ValidationIssue(
                    code="invalid_volume",
                    severity="error",
                    message="volume must be finite and non-negative",
                    row_count=invalid_volume_count,
                )
            )

    if "amount" in df.columns:
        invalid_amount_count = int(_invalid_nonnegative_numeric_mask(df["amount"]).sum())
        if invalid_amount_count:
            issues.append(
                ValidationIssue(
                    code="invalid_amount",
                    severity="error",
                    message="amount must be finite and non-negative",
                    row_count=invalid_amount_count,
                )
            )

    if "is_tradable" in df.columns:
        invalid_tradable_count = int(_invalid_bool_mask(df["is_tradable"]).sum())
        if invalid_tradable_count:
            issues.append(
                ValidationIssue(
                    code="invalid_is_tradable",
                    severity="error",
                    message="is_tradable must contain bool values",
                    row_count=invalid_tradable_count,
                )
            )

    if {"is_tradable", "volume"}.issubset(df.columns):
        warning_count = int((_bool_false_mask(df["is_tradable"]) & (_numeric(df["volume"]) > 0)).sum())
        if warning_count:
            issues.append(
                ValidationIssue(
                    code="nontradable_with_volume",
                    severity="warning",
                    message="Rows with is_tradable=False should have zero volume",
                    row_count=warning_count,
                )
            )

    return issues


def raise_on_errors(issues: list[ValidationIssue]) -> None:
    """Raise ValueError if any issue has severity='error'."""

    errors = [issue for issue in issues if issue.severity == "error"]
    if not errors:
        return

    details = "; ".join(
        f"{issue.code}: {issue.message} ({issue.row_count} rows)" for issue in errors
    )
    raise ValueError(f"Panel validation failed with {len(errors)} error issue(s): {details}")


def _date_order_issues(df: pd.DataFrame) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    symbols = df["symbol"].astype("string")
    usable = parsed_dates.notna() & symbols.notna()

    if usable.any():
        ordered_subset = pd.DataFrame(
            {"date": parsed_dates.loc[usable], "symbol": symbols.loc[usable]},
            index=df.index[usable],
        )
        decreases = ordered_subset.groupby("symbol", sort=False)["date"].diff() < pd.Timedelta(0)
        decrease_count = int(decreases.sum())
        if decrease_count:
            issues.append(
                ValidationIssue(
                    code="unsorted_symbol_dates",
                    severity="error",
                    message="Dates must be ascending within each symbol",
                    row_count=decrease_count,
                )
            )

        sorted_index = ordered_subset.sort_values(["date", "symbol"], kind="mergesort").index
        if len(ordered_subset) > 1 and not sorted_index.equals(ordered_subset.index):
            issues.append(
                ValidationIssue(
                    code="not_sorted_by_date_symbol",
                    severity="error",
                    message="Panel must be sorted by date then symbol",
                    row_count=len(ordered_subset),
                )
            )

    return issues


def _ohlc_issues(df: pd.DataFrame) -> list[ValidationIssue]:
    numeric = df.loc[:, _OHLC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    finite = pd.DataFrame(
        np.isfinite(numeric.to_numpy(dtype=float)),
        columns=_OHLC_COLUMNS,
        index=df.index,
    )
    positive = numeric > 0
    valid_values = (finite & positive).all(axis=1)
    invalid_value_count = int((~valid_values).sum())

    issues: list[ValidationIssue] = []
    if invalid_value_count:
        issues.append(
            ValidationIssue(
                code="invalid_ohlc_values",
                severity="error",
                message="open/high/low/close must be finite positive numbers",
                row_count=invalid_value_count,
            )
        )

    high_required = numeric[["open", "close", "low"]].max(axis=1)
    low_required = numeric[["open", "close", "high"]].min(axis=1)
    invalid_bounds = valid_values & (
        (numeric["high"] < high_required) | (numeric["low"] > low_required)
    )
    invalid_bounds_count = int(invalid_bounds.sum())
    if invalid_bounds_count:
        issues.append(
            ValidationIssue(
                code="invalid_ohlc_bounds",
                severity="error",
                message="high/low must bound open, close, and each other",
                row_count=invalid_bounds_count,
            )
        )

    return issues


def _empty_date_mask(series: pd.Series) -> pd.Series:
    as_string = series.astype("string").str.strip().eq("").fillna(False)
    return series.isna() | as_string


def _empty_symbol_mask(series: pd.Series) -> pd.Series:
    as_string = series.astype("string").str.strip().eq("").fillna(False)
    return series.isna() | as_string


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _invalid_nonnegative_numeric_mask(series: pd.Series) -> pd.Series:
    numeric = _numeric(series)
    finite = pd.Series(np.isfinite(numeric.to_numpy(dtype=float)), index=series.index)
    return ~finite | (numeric < 0)


def _invalid_bool_mask(series: pd.Series) -> pd.Series:
    if is_bool_dtype(series.dtype):
        return series.isna()
    return ~series.map(lambda value: isinstance(value, (bool, np.bool_)))


def _bool_false_mask(series: pd.Series) -> pd.Series:
    return series.map(lambda value: isinstance(value, (bool, np.bool_)) and not bool(value))
