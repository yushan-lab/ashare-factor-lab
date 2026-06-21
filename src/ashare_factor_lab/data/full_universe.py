"""Full historical universe symbol master and membership layers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hashlib
import json
import pandas as pd

from ashare_factor_lab.data.baostock_mapping import baostock_code_to_symbol, symbol_to_baostock_code
from ashare_factor_lab.data.baostock_universe import expand_baostock_membership


@dataclass(frozen=True)
class MembershipLayers:
    raw_daily: pd.DataFrame
    effective_daily: pd.DataFrame
    adjustments: pd.DataFrame


def build_membership_layers(raw_daily: pd.DataFrame, stock_basic: pd.DataFrame) -> MembershipLayers:
    raw = raw_daily.copy()
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw["symbol"] = raw["symbol"].astype(str).str.zfill(6)
    if "is_member" not in raw.columns:
        raw["is_member"] = True
    raw["is_member"] = raw["is_member"].astype("boolean").fillna(False).astype(bool)
    basic = _prepare_stock_basic(stock_basic)
    merged = raw.merge(
        basic.loc[:, ["symbol", "ipoDate", "outDate", "type"]],
        on="symbol",
        how="left",
    )
    reason = pd.Series("none", index=merged.index, dtype="object")
    invalid_symbol = ~merged["symbol"].astype(str).str.fullmatch(r"\d{6}")
    before_ipo = merged["ipoDate"].notna() & (merged["date"] < merged["ipoDate"])
    after_delist = merged["outDate"].notna() & (merged["date"] >= merged["outDate"])
    non_equity = merged["type"].astype("string").notna() & ~merged["type"].astype("string").isin(["1"])
    reason.loc[invalid_symbol] = "invalid_symbol"
    reason.loc[before_ipo] = "before_ipo"
    reason.loc[after_delist] = "after_delist"
    reason.loc[non_equity] = "non_equity_security"
    effective_is_member = merged["is_member"] & reason.eq("none")
    adjustments = pd.DataFrame(
        {
            "date": merged["date"],
            "symbol": merged["symbol"],
            "original_is_member": merged["is_member"].astype(object),
            "effective_is_member": effective_is_member.astype(object),
            "adjustment_reason": reason,
            "ipo_date": merged["ipoDate"],
            "out_date": merged["outDate"],
            "source_snapshot_date": pd.to_datetime(merged.get("source_snapshot_date"), errors="coerce"),
        }
    )
    effective = raw.loc[effective_is_member.to_numpy()].copy().reset_index(drop=True)
    return MembershipLayers(
        raw_daily=raw.sort_values(["date", "symbol"]).reset_index(drop=True),
        effective_daily=effective.sort_values(["date", "symbol"]).reset_index(drop=True),
        adjustments=adjustments.sort_values(["date", "symbol"]).reset_index(drop=True),
    )


def build_symbol_master(
    snapshots: pd.DataFrame,
    effective_membership: pd.DataFrame,
    stock_basic: pd.DataFrame,
) -> pd.DataFrame:
    snaps = snapshots.copy()
    snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"], errors="coerce")
    snaps["symbol"] = snaps["symbol"].astype(str).str.zfill(6)
    membership = effective_membership.copy()
    membership["date"] = pd.to_datetime(membership["date"], errors="coerce")
    membership["symbol"] = membership["symbol"].astype(str).str.zfill(6)
    basic = _prepare_stock_basic(stock_basic)

    symbols = sorted(snaps["symbol"].dropna().unique().tolist())
    records: list[dict[str, Any]] = []
    for symbol in symbols:
        symbol_snaps = snaps.loc[snaps["symbol"].eq(symbol)]
        symbol_membership = membership.loc[membership["symbol"].eq(symbol)]
        basic_row = basic.loc[basic["symbol"].eq(symbol)].head(1)
        basic_data = basic_row.iloc[0].to_dict() if not basic_row.empty else {}
        sources = set(symbol_snaps.get("constituent_source", pd.Series(dtype=str)).dropna().astype(str))
        records.append(
            {
                "symbol": symbol,
                "exchange": "sh" if symbol.startswith(("5", "6", "9")) else "sz",
                "code_name": basic_data.get("code_name") or _first_value(symbol_snaps, "name") or symbol,
                "ipo_date": basic_data.get("ipoDate", pd.NaT),
                "out_date": basic_data.get("outDate", pd.NaT),
                "first_membership_date": symbol_membership["date"].min() if not symbol_membership.empty else pd.NaT,
                "last_membership_date": symbol_membership["date"].max() if not symbol_membership.empty else pd.NaT,
                "membership_session_count": _membership_session_count(symbol_membership),
                "membership_snapshot_count": int(symbol_snaps["snapshot_date"].nunique()),
                "ever_hs300": "hs300" in sources or "both" in sources,
                "ever_csi500": "csi500" in sources or "both" in sources,
                "ever_both": "both" in sources,
                "security_type": basic_data.get("type", pd.NA),
                "provider": "baostock",
                "selected_for_full_download": True,
            }
        )
    return pd.DataFrame.from_records(records).sort_values("symbol").reset_index(drop=True)


def ensure_full_universe_artifacts(
    universe_root: Path,
    start_date: str,
    end_date: str,
    force_rebuild_derived: bool = False,
) -> dict[str, pd.DataFrame]:
    root = Path(universe_root)
    master_path = root / "universe_symbol_master.parquet"
    if master_path.exists() and not (root / "snapshots.parquet").exists():
        master = pd.read_parquet(master_path)
        empty_membership = pd.DataFrame(columns=["date", "symbol", "is_member", "source_snapshot_date"])
        empty_adjustments = pd.DataFrame(
            columns=[
                "date",
                "symbol",
                "original_is_member",
                "effective_is_member",
                "adjustment_reason",
                "ipo_date",
                "out_date",
                "source_snapshot_date",
            ]
        )
        return {
            "snapshots": pd.DataFrame(),
            "stock_basic": pd.DataFrame(),
            "membership_raw_daily": empty_membership,
            "membership_effective_daily": empty_membership,
            "membership_adjustments": empty_adjustments,
            "symbol_master": master,
        }
    snapshots = pd.read_parquet(root / "snapshots.parquet")
    stock_basic = pd.read_parquet(root / "stock_basic.parquet")
    raw_path = root / "membership_raw_daily.parquet"
    effective_path = root / "membership_effective_daily.parquet"
    adjustments_path = root / "membership_adjustments.parquet"
    if raw_path.exists() and effective_path.exists() and adjustments_path.exists() and not force_rebuild_derived:
        raw = pd.read_parquet(raw_path)
        effective = pd.read_parquet(effective_path)
        adjustments = pd.read_parquet(adjustments_path)
    else:
        if raw_path.exists():
            raw = pd.read_parquet(raw_path)
        elif (root / "membership_daily.parquet").exists():
            existing = pd.read_parquet(root / "membership_daily.parquet")
            calendar = pd.DatetimeIndex(pd.to_datetime(existing["date"], errors="coerce").dropna().unique()).sort_values()
            raw, _ = expand_baostock_membership(snapshots, calendar, start_date=start_date, end_date=end_date)
        else:
            raise FileNotFoundError(root / "membership_daily.parquet")
        layers = build_membership_layers(raw, stock_basic)
        raw = layers.raw_daily
        effective = layers.effective_daily
        adjustments = layers.adjustments
        if not raw_path.exists():
            _atomic_write_parquet(raw, raw_path)
        _write_rebuild_manifest(root, [effective_path, adjustments_path, master_path])
        _atomic_write_parquet(effective, effective_path)
        _atomic_write_parquet(adjustments, adjustments_path)
    if master_path.exists() and not force_rebuild_derived:
        master = pd.read_parquet(master_path)
    else:
        master = build_symbol_master(snapshots, effective, stock_basic)
        _atomic_write_parquet(master, master_path)
    return {
        "snapshots": snapshots,
        "stock_basic": stock_basic,
        "membership_raw_daily": raw,
        "membership_effective_daily": effective,
        "membership_adjustments": adjustments,
        "symbol_master": master,
    }


def _prepare_stock_basic(stock_basic: pd.DataFrame) -> pd.DataFrame:
    if stock_basic.empty:
        return pd.DataFrame(columns=["symbol", "code_name", "ipoDate", "outDate", "type", "status"])
    basic = stock_basic.copy()
    basic["symbol"] = basic["code"].map(baostock_code_to_symbol)
    basic["expected_code"] = basic["symbol"].map(symbol_to_baostock_code)
    basic["prefix_match"] = basic["code"].astype(str).eq(basic["expected_code"])
    basic["ipoDate"] = pd.to_datetime(basic.get("ipoDate"), errors="coerce")
    basic["outDate"] = pd.to_datetime(basic.get("outDate"), errors="coerce")
    return basic.sort_values(["symbol", "prefix_match"], ascending=[True, False]).drop_duplicates("symbol")


def _first_value(frame: pd.DataFrame, column: str) -> Any:
    if column not in frame.columns or frame.empty:
        return None
    values = frame[column].dropna()
    return values.iloc[0] if not values.empty else None


def _membership_session_count(membership: pd.DataFrame) -> int:
    if membership.empty:
        return 0
    dates = pd.Series(pd.to_datetime(membership["date"], errors="coerce").dropna().sort_values().unique())
    if dates.empty:
        return 0
    gaps = dates.diff().dt.days.fillna(1)
    return int((gaps > 7).sum() + 1)


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def _write_rebuild_manifest(root: Path, paths: list[Path]) -> None:
    manifest = {
        "operation": "rebuild_universe_derived",
        "old_file_hashes": {path.name: _sha256(path) for path in paths if path.exists()},
        "rebuilt_at_utc": pd.Timestamp.utcnow().isoformat(),
    }
    (root / "derived_rebuild_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()
