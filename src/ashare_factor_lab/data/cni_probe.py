"""CNI universe diagnostics and conservative reconstruction helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_factor_lab.data.akshare_mapping import normalize_cni_index_snapshots
from ashare_factor_lab.data.manifest import write_json


def analyze_cni_probe(
    index_code: str,
    cutoff_date: str,
    index_metadata: pd.DataFrame,
    historical_samples: pd.DataFrame,
    historical_adjustments: pd.DataFrame,
) -> dict[str, Any]:
    cutoff = pd.to_datetime(cutoff_date)
    metadata = _analyze_index_metadata(index_code, index_metadata)
    samples = _analyze_historical_samples(cutoff, historical_samples)
    adjustments = _analyze_historical_adjustments(historical_adjustments)
    cni_usable = (
        not metadata["index_code_mismatch"]
        and samples["cutoff_or_before_snapshot_count"] > 0
        and not samples["all_rows_after_cutoff"]
    )
    return {
        "index_code": index_code,
        "cutoff_date": cutoff.strftime("%Y-%m-%d"),
        "index_metadata": metadata,
        "historical_samples": samples,
        "historical_adjustments": adjustments,
        "cni_usable": bool(cni_usable),
        "failure_reason": None if cni_usable else _cni_failure_reason(metadata, samples, adjustments),
    }


def write_cni_probe_artifacts(
    output: Path,
    index_metadata: pd.DataFrame,
    historical_samples: pd.DataFrame,
    historical_adjustments: pd.DataFrame,
    analysis: dict[str, Any],
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    index_metadata.to_parquet(output / "index_metadata.parquet", index=False)
    historical_samples.to_parquet(output / "historical_samples.parquet", index=False)
    historical_adjustments.to_parquet(output / "historical_adjustments.parquet", index=False)
    write_json(output / "cni_probe.json", analysis)
    (output / "cni_probe.md").write_text(_cni_probe_markdown(analysis), encoding="utf-8")


def reconstruct_membership_from_adjustments(
    initial_snapshot: pd.DataFrame | None,
    adjustments: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Reconstruct only when an initial snapshot and clear +/- semantics exist."""

    if initial_snapshot is None or initial_snapshot.empty:
        raise ValueError("initial_snapshot_required")
    if adjustments.empty:
        raise ValueError("adjustments_required")

    type_col = _find_column(adjustments, ["adjustment_type", "type", "调整类型", "变动类型"])
    if type_col is None:
        raise ValueError("adjustment_type_required")
    allowed = {"+", "-", "add", "delete", "in", "out"}
    observed = {str(value).strip().lower() for value in adjustments[type_col].dropna().unique()}
    if not observed.issubset(allowed):
        raise ValueError(f"unknown_adjustment_semantics: {sorted(observed)}")

    raise ValueError("adjustment_reconstruction_not_enabled_without_verified_semantics")


def _analyze_index_metadata(index_code: str, df: pd.DataFrame) -> dict[str, Any]:
    code_col = _find_column(df, ["index_code", "指数代码", "代码", "样本代码"])
    name_col = _find_column(df, ["index_name", "指数简称", "指数名称", "简称", "名称"])
    sample_col = _find_column(df, ["sample_count", "样本数量", "样本数", "成份数量"])
    matched = df.iloc[0:0].copy()
    if code_col is not None:
        matched = df.loc[df[code_col].astype(str).str.strip().eq(index_code)].copy()
    actual_name = None
    sample_count = None
    if not matched.empty and name_col is not None:
        actual_name = str(matched.iloc[0][name_col])
    if not matched.empty and sample_col is not None:
        sample_count = _json_scalar(pd.to_numeric(matched.iloc[0][sample_col], errors="coerce"))
    candidates = df.iloc[0:0].copy()
    if name_col is not None:
        names = df[name_col].astype(str)
        candidates = df.loc[names.str.contains("国证1000|1000", regex=True, na=False)].copy()
    mismatch = matched.empty or (actual_name is not None and "1000" not in actual_name)
    return {
        "row_count": int(len(df)),
        "matched_code_count": int(len(matched)),
        "actual_index_name": actual_name,
        "sample_count": sample_count,
        "candidate_count": int(len(candidates)),
        "candidate_rows": _records(candidates.head(20)),
        "index_code_mismatch": bool(mismatch),
    }


def _analyze_historical_samples(cutoff: pd.Timestamp, df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {
            "row_count": 0,
            "snapshot_count": 0,
            "first_snapshot_date": None,
            "last_snapshot_date": None,
            "cutoff_or_before_snapshot_count": 0,
            "members_per_snapshot": {},
            "all_rows_after_cutoff": False,
        }
    normalized = normalize_cni_index_snapshots(df)
    dates = pd.to_datetime(normalized["snapshot_date"])
    members = normalized.groupby("snapshot_date")["symbol"].nunique().sort_index()
    cutoff_or_before = dates.loc[dates <= cutoff].drop_duplicates()
    return {
        "row_count": int(len(normalized)),
        "snapshot_count": int(dates.nunique()),
        "first_snapshot_date": dates.min().strftime("%Y-%m-%d"),
        "last_snapshot_date": dates.max().strftime("%Y-%m-%d"),
        "cutoff_or_before_snapshot_count": int(len(cutoff_or_before)),
        "members_per_snapshot": {
            pd.Timestamp(index).strftime("%Y-%m-%d"): int(value) for index, value in members.items()
        },
        "all_rows_after_cutoff": bool((dates > cutoff).all()),
    }


def _analyze_historical_adjustments(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {
            "row_count": 0,
            "first_start_date": None,
            "last_end_date": None,
            "adjustment_types": [],
            "covers_2023_2025": False,
            "records_per_interval": {},
        }
    start_col = _find_column(df, ["start_date", "开始日期", "纳入日期", "生效日期", "日期"])
    end_col = _find_column(df, ["end_date", "结束日期", "调出日期"])
    type_col = _find_column(df, ["adjustment_type", "调整类型", "变动类型"])
    starts = pd.to_datetime(df[start_col], errors="coerce") if start_col else pd.Series(dtype="datetime64[ns]")
    ends = pd.to_datetime(df[end_col], errors="coerce") if end_col else pd.Series(dtype="datetime64[ns]")
    types = sorted(df[type_col].dropna().astype(str).unique().tolist()) if type_col else []
    interval_key = starts.dt.strftime("%Y-%m-%d").fillna("unknown") if not starts.empty else pd.Series(["unknown"] * len(df))
    return {
        "row_count": int(len(df)),
        "first_start_date": _date_or_none(starts.min()) if not starts.empty else None,
        "last_end_date": _date_or_none(ends.max()) if not ends.empty else None,
        "adjustment_types": types,
        "covers_2023_2025": bool((starts <= pd.Timestamp("2023-01-01")).any() and (ends >= pd.Timestamp("2025-12-31")).any())
        if not starts.empty and not ends.empty
        else False,
        "records_per_interval": {str(index): int(value) for index, value in interval_key.value_counts().sort_index().items()},
    }


def _cni_failure_reason(metadata: dict[str, Any], samples: dict[str, Any], adjustments: dict[str, Any]) -> str:
    if metadata["index_code_mismatch"]:
        return "index_code_mismatch"
    if samples["all_rows_after_cutoff"] or samples["cutoff_or_before_snapshot_count"] == 0:
        return "no_snapshot_on_or_before_cutoff"
    if adjustments["row_count"] == 0:
        return "no_reconstructable_adjustments"
    return "unusable_cni_history"


def _cni_probe_markdown(analysis: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# CNI Universe Probe",
            "",
            f"- index_code: {analysis['index_code']}",
            f"- cutoff_date: {analysis['cutoff_date']}",
            f"- cni_usable: {analysis['cni_usable']}",
            f"- failure_reason: {analysis['failure_reason']}",
            "",
            "## JSON",
            "```json",
            json.dumps(analysis, indent=2, ensure_ascii=False),
            "```",
            "",
        ]
    )


def _find_column(df: pd.DataFrame, names: list[str]) -> str | None:
    normalized = {str(column).strip().replace(" ", "").lower(): column for column in df.columns}
    for name in names:
        key = str(name).strip().replace(" ", "").lower()
        if key in normalized:
            return normalized[key]
    return None


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.astype(object).where(pd.notna(df), None).to_json(orient="records", force_ascii=False))


def _date_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _json_scalar(value: Any) -> int | float | str | None:
    if pd.isna(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value.item() if hasattr(value, "item") else value
