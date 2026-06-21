from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.full_audit import audit_full_snapshot


def test_full_audit_fixture_allows_suspended_placeholder_and_writes_frozen(tmp_path) -> None:
    root = tmp_path / "processed"
    market_dir = root / "market_panel" / "year=2025"
    market_dir.mkdir(parents=True)
    metadata = root / "metadata"
    metadata.mkdir(parents=True)
    panel = pd.DataFrame(
        [
            _row("2025-02-17", "300114", tradestatus=0, suspended=True),
            _row("2025-09-04", "601989", tradestatus=1, suspended=False),
        ]
    )
    panel.to_parquet(market_dir / "part.parquet", index=False)
    membership_raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-02-17", "2025-09-04", "2025-09-05"]),
            "symbol": ["300114", "601989", "601989"],
            "source_snapshot_date": pd.to_datetime(["2025-01-31"] * 3),
        }
    )
    membership_effective = membership_raw.loc[membership_raw["date"].ne(pd.Timestamp("2025-09-05"))].copy()
    for name, frame in [("membership_raw_daily", membership_raw), ("membership_effective_daily", membership_effective)]:
        path = root / name
        path.mkdir()
        frame.to_parquet(path / "part.parquet", index=False)
    eligibility = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-02-17", "2025-09-04"]),
            "symbol": ["300114", "601989"],
            "is_member": [True, True],
            "eligible_for_signal": [False, True],
            "can_buy_base": [False, True],
            "can_sell_base": [False, True],
            "is_market_open_for_symbol": [False, True],
            "is_st": [False, False],
        }
    )
    eligibility_path = root / "eligibility_daily"
    eligibility_path.mkdir()
    eligibility.to_parquet(eligibility_path / "part.parquet", index=False)
    pd.DataFrame({"symbol": ["300114", "601989"]}).to_parquet(metadata / "universe_symbol_master.parquet", index=False)
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-09-05"]),
            "symbol": ["601989"],
            "adjustment_reason": ["after_delist"],
            "effective_is_member": [False],
            "original_is_member": [True],
        }
    ).to_parquet(metadata / "membership_adjustments.parquet", index=False)
    (metadata / "build_manifest.json").write_text('{"dataset_id":"baostock_hs300_csi500_2014_2025_v1","real_data":true}', encoding="utf-8")

    result = audit_full_snapshot(root, tmp_path / "audit")

    assert result["error_count"] == 0
    metrics = result["metrics"]
    assert metrics["member_session_record_coverage"] == 1.0
    assert metrics["open_member_session_valid_quote_coverage"] == 1.0
    assert metrics["open_member_session_adjusted_price_coverage"] == 1.0
    assert metrics["raw_adjusted_date_mismatch_count"] == 0
    assert metrics["suspended_placeholder_count"] == 1
    assert metrics["missing_member_record_count"] == 0
    assert (metadata / "FROZEN").exists()


def test_full_audit_flags_open_session_missing_ohlc_and_alignment_mismatch(tmp_path) -> None:
    root = tmp_path / "processed"
    market_dir = root / "market_panel" / "year=2025"
    market_dir.mkdir(parents=True)
    metadata = root / "metadata"
    metadata.mkdir(parents=True)
    panel = pd.DataFrame([_row("2025-01-02", "000001", tradestatus=1, suspended=True)])
    panel.loc[0, "raw_record_present"] = True
    panel.loc[0, "adjusted_record_present"] = False
    panel.loc[0, "raw_adjusted_date_mismatch"] = True
    panel.loc[0, "is_suspended_placeholder"] = False
    panel.to_parquet(market_dir / "part.parquet", index=False)
    member = pd.DataFrame({"date": pd.to_datetime(["2025-01-02"]), "symbol": ["000001"]})
    for name in ["membership_raw_daily", "membership_effective_daily"]:
        path = root / name
        path.mkdir()
        member.to_parquet(path / "part.parquet", index=False)
    eligibility_path = root / "eligibility_daily"
    eligibility_path.mkdir()
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-02"]),
            "symbol": ["000001"],
            "is_member": [True],
            "eligible_for_signal": [False],
            "can_buy_base": [False],
            "can_sell_base": [False],
            "is_market_open_for_symbol": [False],
            "is_st": [False],
        }
    ).to_parquet(eligibility_path / "part.parquet", index=False)
    pd.DataFrame({"symbol": ["000001"]}).to_parquet(metadata / "universe_symbol_master.parquet", index=False)
    pd.DataFrame(columns=["adjustment_reason", "effective_is_member"]).to_parquet(metadata / "membership_adjustments.parquet", index=False)

    result = audit_full_snapshot(root, tmp_path / "audit")

    codes = {error["code"] for error in result["errors"]}
    assert "invalid_open_session_ohlc" in codes
    assert "raw_adjusted_date_mismatch" in codes
    assert not (metadata / "FROZEN").exists()


def _row(date: str, symbol: str, tradestatus: int, suspended: bool) -> dict[str, object]:
    if suspended:
        open_value = high = low = close = pd.NA
        adj_open = adj_high = adj_low = adj_close = pd.NA
        volume = amount = 0.0
    else:
        open_value, high, low, close = 10.0, 11.0, 9.0, 10.5
        adj_open, adj_high, adj_low, adj_close = 10.0, 11.0, 9.0, 10.5
        volume, amount = 100.0, 1000.0
    return {
        "date": pd.Timestamp(date),
        "symbol": symbol,
        "open": open_value,
        "high": high,
        "low": low,
        "close": close,
        "preclose": pd.NA,
        "adj_open": adj_open,
        "adj_high": adj_high,
        "adj_low": adj_low,
        "adj_close": adj_close,
        "volume": volume,
        "amount": amount,
        "turnover_rate": 0.01,
        "tradestatus": tradestatus,
        "is_st": 0,
        "pct_change": pd.NA,
        "pe_ttm": 1.0,
        "pb_mrq": 1.0,
        "ps_ttm": 1.0,
        "pcf_ncf_ttm": 1.0,
        "is_tradable": not suspended,
        "source": "baostock",
        "raw_record_present": True,
        "adjusted_record_present": True,
        "raw_adjusted_date_mismatch": False,
        "is_suspended_placeholder": suspended,
    }
