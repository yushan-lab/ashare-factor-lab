"""Explain market rows that are outside the active universe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def explain_nonmember_rows(
    market_panel: pd.DataFrame,
    universe_daily: pd.DataFrame,
    eligibility: pd.DataFrame | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    market = _keys(market_panel)
    universe = _keys(universe_daily)
    if market.empty:
        examples = market.assign(reason=pd.Series(dtype=str))
    else:
        universe_keys = universe.loc[:, ["date", "symbol"]].drop_duplicates()
        merged = market.merge(universe_keys.assign(_is_member_row=True), on=["date", "symbol"], how="left")
        examples = merged.loc[~merged["_is_member_row"].eq(True)].drop(columns=["_is_member_row"])
        examples["reason"] = examples.apply(lambda row: _classify(row, universe), axis=1)

    signal_eligible_nonmember_count = _signal_eligible_nonmember_count(examples, eligibility)
    reason_counts = {str(key): int(value) for key, value in examples["reason"].value_counts().sort_index().items()}
    by_symbol = (
        examples.groupby(["symbol", "reason"]).size().rename("row_count").reset_index()
        if not examples.empty
        else pd.DataFrame(columns=["symbol", "reason", "row_count"])
    )
    by_date = (
        examples.groupby(["date", "reason"]).size().rename("row_count").reset_index()
        if not examples.empty
        else pd.DataFrame(columns=["date", "reason", "row_count"])
    )
    warnings: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if reason_counts.get("unexplained", 0):
        warnings.append(
            {
                "code": "unexplained_nonmember_rows",
                "message": "Some non-member price rows could not be classified",
                "row_count": reason_counts["unexplained"],
            }
        )
    if signal_eligible_nonmember_count:
        errors.append(
            {
                "code": "nonmember_signal_eligible",
                "message": "A non-member price row was marked eligible_for_signal",
                "row_count": signal_eligible_nonmember_count,
            }
        )

    summary = {
        "nonmember_row_count": int(len(examples)),
        "market_row_count": int(len(market)),
        "nonmember_ratio": float(len(examples) / len(market)) if len(market) else 0.0,
        "reason_counts": reason_counts,
        "symbol_count": int(examples["symbol"].nunique()) if not examples.empty else 0,
        "first_date": _date_or_none(examples["date"].min()) if not examples.empty else None,
        "last_date": _date_or_none(examples["date"].max()) if not examples.empty else None,
        "signal_eligible_nonmember_count": int(signal_eligible_nonmember_count),
        "error_count": len(errors),
        "warning_count": len(warnings),
    }
    result = {
        "summary": summary,
        "warnings": warnings,
        "errors": errors,
        "examples": examples,
        "by_symbol": by_symbol,
        "by_date": by_date,
    }
    if output_dir is not None:
        _write_outputs(result, Path(output_dir))
    return result


def _keys(frame: pd.DataFrame) -> pd.DataFrame:
    if not {"date", "symbol"}.issubset(frame.columns):
        return pd.DataFrame(columns=["date", "symbol"])
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    result["symbol"] = result["symbol"].astype(str).str.zfill(6)
    return result.dropna(subset=["date", "symbol"]).reset_index(drop=True)


def _classify(row: pd.Series, universe: pd.DataFrame) -> str:
    symbol_dates = universe.loc[universe["symbol"].eq(row["symbol"]), "date"].dropna().sort_values()
    if symbol_dates.empty:
        return "missing_universe_snapshot"
    date = pd.Timestamp(row["date"])
    first = pd.Timestamp(symbol_dates.min())
    last = pd.Timestamp(symbol_dates.max())
    if date < first:
        return "before_first_membership"
    if date > last:
        return "after_membership_exit"
    if first < date < last:
        return "between_membership_periods"
    return "unexplained"


def _signal_eligible_nonmember_count(nonmembers: pd.DataFrame, eligibility: pd.DataFrame | None) -> int:
    if eligibility is None or nonmembers.empty or not {"date", "symbol", "eligible_for_signal"}.issubset(eligibility.columns):
        return 0
    eligible = eligibility.copy()
    eligible["date"] = pd.to_datetime(eligible["date"], errors="coerce")
    eligible["symbol"] = eligible["symbol"].astype(str).str.zfill(6)
    merged = nonmembers.loc[:, ["date", "symbol"]].merge(eligible, on=["date", "symbol"], how="left")
    return int(merged["eligible_for_signal"].fillna(False).astype(bool).sum())


def _write_outputs(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "summary": result["summary"],
                "warnings": result["warnings"],
                "errors": result["errors"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    result["by_symbol"].to_parquet(output_dir / "by_symbol.parquet", index=False)
    result["by_date"].to_parquet(output_dir / "by_date.parquet", index=False)
    result["examples"].head(500).to_parquet(output_dir / "examples.parquet", index=False)
    (output_dir / "report.md").write_text(_report(result), encoding="utf-8")


def _report(result: dict[str, Any]) -> str:
    summary = result["summary"]
    return "\n".join(
        [
            "# Non-member Price Row Analysis",
            "",
            f"- Non-member rows: {summary['nonmember_row_count']}",
            f"- Ratio: {summary['nonmember_ratio']:.4f}",
            f"- Date range: {summary['first_date']} to {summary['last_date']}",
            f"- Signal-eligible non-member rows: {summary['signal_eligible_nonmember_count']}",
            "",
            "## Reason Counts",
            json.dumps(summary["reason_counts"], indent=2, ensure_ascii=False),
            "",
            "## Warnings",
            json.dumps(result["warnings"], indent=2, ensure_ascii=False),
            "",
            "## Errors",
            json.dumps(result["errors"], indent=2, ensure_ascii=False),
            "",
        ]
    )


def _date_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")
