from __future__ import annotations

import pandas as pd
import pytest

from ashare_factor_lab.data.cni_probe import analyze_cni_probe, reconstruct_membership_from_adjustments


def test_cni_probe_reports_all_snapshots_after_cutoff() -> None:
    result = analyze_cni_probe(
        index_code="399311",
        cutoff_date="20251231",
        index_metadata=pd.DataFrame(
            {"指数代码": ["399311"], "指数简称": ["国证1000"], "样本数量": [1000]}
        ),
        historical_samples=pd.DataFrame(
            {
                "日期": ["2026-05-29", "2026-05-29"],
                "样本代码": ["000001", "000002"],
                "样本简称": ["A", "B"],
                "所属行业": ["bank", "tech"],
                "总市值": [10.0, 20.0],
                "权重": [1.0, 2.0],
            }
        ),
        historical_adjustments=pd.DataFrame(),
    )

    assert result["historical_samples"]["cutoff_or_before_snapshot_count"] == 0
    assert result["historical_samples"]["all_rows_after_cutoff"] is True
    assert result["cni_usable"] is False


def test_cni_probe_accepts_legal_historical_snapshot() -> None:
    result = analyze_cni_probe(
        index_code="399311",
        cutoff_date="20251231",
        index_metadata=pd.DataFrame({"指数代码": ["399311"], "指数简称": ["国证1000"]}),
        historical_samples=pd.DataFrame(
            {
                "日期": ["2025-12-31", "2025-12-31"],
                "样本代码": ["000001", "000002"],
                "样本简称": ["A", "B"],
                "所属行业": ["bank", "tech"],
                "总市值": [10.0, 20.0],
                "权重": [1.0, 2.0],
            }
        ),
        historical_adjustments=pd.DataFrame(),
    )

    assert result["historical_samples"]["cutoff_or_before_snapshot_count"] == 1
    assert result["cni_usable"] is True


def test_cni_probe_reports_index_name_mismatch() -> None:
    result = analyze_cni_probe(
        index_code="399311",
        cutoff_date="20251231",
        index_metadata=pd.DataFrame({"指数代码": ["399311"], "指数简称": ["not target"]}),
        historical_samples=pd.DataFrame(),
        historical_adjustments=pd.DataFrame(),
    )

    assert result["index_metadata"]["index_code_mismatch"] is True


def test_reconstruct_membership_requires_initial_snapshot() -> None:
    with pytest.raises(ValueError, match="initial_snapshot_required"):
        reconstruct_membership_from_adjustments(
            initial_snapshot=None,
            adjustments=pd.DataFrame({"adjustment_type": ["+"], "symbol": ["000001"]}),
            trading_calendar=pd.to_datetime(["2024-01-02"]),
            start_date="20240101",
            end_date="20240131",
        )
