"""Internal consistency checks for Baostock real-data panels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def check_internal_consistency(panel: pd.DataFrame, output_dir: Path | None = None) -> dict[str, Any]:
    data = panel.copy()
    if "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if "symbol" in data.columns:
        data["symbol"] = data["symbol"].astype(str).str.zfill(6)

    violations = []
    violations.extend(_pct_change_violations(data))
    violations.extend(_adjusted_return_violations(data))
    violations.extend(_duplicate_date_violations(data))
    violations.extend(_raw_adjusted_alignment_violations(data))
    violations.extend(_unit_violations(data))
    frame = pd.DataFrame.from_records(
        violations,
        columns=["code", "severity", "date", "symbol", "message", "observed", "expected"],
    )
    summary = {
        "row_count": int(len(data)),
        "symbol_count": int(data["symbol"].nunique()) if "symbol" in data.columns else 0,
        "violation_count": int(len(frame)),
        "error_count": int(frame["severity"].eq("error").sum()) if not frame.empty else 0,
        "warning_count": int(frame["severity"].eq("warning").sum()) if not frame.empty else 0,
        "date_range": {
            "start": _date_or_none(data["date"].min()) if "date" in data.columns and not data.empty else None,
            "end": _date_or_none(data["date"].max()) if "date" in data.columns and not data.empty else None,
        },
    }
    result = {"summary": summary, "violations": frame}
    if output_dir is not None:
        _write_outputs(result, Path(output_dir))
    return result


def _pct_change_violations(data: pd.DataFrame) -> list[dict[str, Any]]:
    required = {"date", "symbol", "close", "preclose", "pct_change"}
    if not required.issubset(data.columns):
        return []
    close = pd.to_numeric(data["close"], errors="coerce")
    preclose = pd.to_numeric(data["preclose"], errors="coerce")
    pct_change = pd.to_numeric(data["pct_change"], errors="coerce")
    expected = close / preclose - 1.0
    valid = np.isfinite(expected.to_numpy(dtype=float)) & np.isfinite(pct_change.to_numpy(dtype=float)) & (preclose > 0)
    mismatch = pd.Series(valid, index=data.index) & (pct_change.sub(expected).abs() > 0.015)
    return [
        {
            "code": "pct_change_mismatch",
            "severity": "warning",
            "date": row["date"],
            "symbol": row["symbol"],
            "message": "pct_change differs from close/preclose return",
            "observed": float(pct_change.loc[index]) if pd.notna(pct_change.loc[index]) else None,
            "expected": float(expected.loc[index]) if pd.notna(expected.loc[index]) else None,
        }
        for index, row in data.loc[mismatch, ["date", "symbol"]].iterrows()
    ]


def _adjusted_return_violations(data: pd.DataFrame) -> list[dict[str, Any]]:
    if not {"date", "symbol", "adj_close"}.issubset(data.columns):
        return []
    ordered = data.sort_values(["symbol", "date"]).copy()
    returns = ordered.groupby("symbol")["adj_close"].pct_change()
    finite = np.isfinite(returns.fillna(0.0).to_numpy(dtype=float))
    extreme = returns.abs() > 0.5
    rows = ordered.loc[(~pd.Series(finite, index=ordered.index)) | extreme]
    return [
        {
            "code": "adjusted_return_anomaly",
            "severity": "warning",
            "date": row["date"],
            "symbol": row["symbol"],
            "message": "adjusted close return is non-finite or extremely large",
            "observed": float(returns.loc[index]) if pd.notna(returns.loc[index]) else None,
            "expected": None,
        }
        for index, row in rows.loc[:, ["date", "symbol"]].iterrows()
    ]


def _duplicate_date_violations(data: pd.DataFrame) -> list[dict[str, Any]]:
    if not {"date", "symbol"}.issubset(data.columns):
        return []
    duplicates = data.loc[data.duplicated(["date", "symbol"], keep=False), ["date", "symbol"]]
    return [
        {
            "code": "duplicate_symbol_date",
            "severity": "error",
            "date": row["date"],
            "symbol": row["symbol"],
            "message": "same symbol has duplicate date rows",
            "observed": None,
            "expected": None,
        }
        for _, row in duplicates.iterrows()
    ]


def _raw_adjusted_alignment_violations(data: pd.DataFrame) -> list[dict[str, Any]]:
    adj_columns = ["adj_open", "adj_high", "adj_low", "adj_close"]
    if not set(adj_columns).issubset(data.columns):
        return []
    missing = data.loc[data.loc[:, adj_columns].isna().any(axis=1), ["date", "symbol"]]
    return [
        {
            "code": "raw_adjusted_unaligned",
            "severity": "warning",
            "date": row["date"],
            "symbol": row["symbol"],
            "message": "raw row has missing adjusted OHLC values",
            "observed": None,
            "expected": "non-null adjusted OHLC",
        }
        for _, row in missing.iterrows()
    ]


def _unit_violations(data: pd.DataFrame) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    if "turnover_rate" in data.columns:
        turnover = pd.to_numeric(data["turnover_rate"], errors="coerce")
        rows = data.loc[turnover > 1.0, ["date", "symbol"]]
        for index, row in rows.iterrows():
            violations.append(
                {
                    "code": "turnover_rate_not_decimal",
                    "severity": "warning",
                    "date": row["date"],
                    "symbol": row["symbol"],
                    "message": "turnover_rate appears not to be decimal-scaled",
                    "observed": float(turnover.loc[index]),
                    "expected": "<= 1.0 for normal daily turnover",
                }
            )
    if {"volume", "amount"}.issubset(data.columns):
        volume = pd.to_numeric(data["volume"], errors="coerce")
        amount = pd.to_numeric(data["amount"], errors="coerce")
        tiny = data.loc[(volume > 0) & (amount > 0) & (amount / volume < 0.01), ["date", "symbol"]]
        for index, row in tiny.iterrows():
            violations.append(
                {
                    "code": "amount_volume_scale_suspicious",
                    "severity": "warning",
                    "date": row["date"],
                    "symbol": row["symbol"],
                    "message": "amount/volume scale is suspiciously small",
                    "observed": float((amount / volume).loc[index]),
                    "expected": "roughly price scale in CNY/share",
                }
            )
    return violations


def _write_outputs(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(result["summary"])
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    result["violations"].to_parquet(output_dir / "violations.parquet", index=False)
    (output_dir / "report.md").write_text(_report(result), encoding="utf-8")


def _report(result: dict[str, Any]) -> str:
    summary = result["summary"]
    return "\n".join(
        [
            "# Baostock Internal Consistency",
            "",
            f"- Rows: {summary['row_count']}",
            f"- Symbols: {summary['symbol_count']}",
            f"- Violations: {summary['violation_count']}",
            f"- Errors: {summary['error_count']}",
            f"- Warnings: {summary['warning_count']}",
            "",
        ]
    )


def _date_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")
