"""Dynamic universe construction without lookahead."""

from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.akshare_mapping import normalize_symbol


def select_pilot_symbols(
    snapshots: pd.DataFrame,
    as_of_date: str,
    max_symbols: int,
) -> list[str]:
    """Select a deterministic pilot universe from the latest known snapshot."""

    if max_symbols <= 0:
        return []

    panel = snapshots.copy()
    panel["snapshot_date"] = pd.to_datetime(panel["snapshot_date"], errors="coerce")
    panel["symbol"] = panel["symbol"].map(normalize_symbol)
    cutoff = pd.to_datetime(as_of_date)
    eligible = panel.loc[panel["snapshot_date"].notna() & (panel["snapshot_date"] <= cutoff)].copy()
    if eligible.empty:
        raise ValueError("no_universe_snapshot_on_or_before_cutoff")

    latest_date = eligible["snapshot_date"].max()
    latest = eligible.loc[eligible["snapshot_date"] == latest_date].copy()
    if "index_weight" in latest.columns and latest["index_weight"].notna().any():
        latest = latest.sort_values(["index_weight", "symbol"], ascending=[False, True], kind="mergesort")
    else:
        latest = latest.sort_values("symbol", kind="mergesort")

    return latest["symbol"].drop_duplicates().head(max_symbols).tolist()


def expand_membership(
    snapshots: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    start_date: str,
    end_date: str,
    information_lag_sessions: int = 1,
) -> pd.DataFrame:
    """Expand constituent snapshots to daily membership using only known information."""

    if information_lag_sessions < 0:
        raise ValueError("information_lag_sessions must be non-negative")

    calendar = pd.DatetimeIndex(pd.to_datetime(trading_calendar)).dropna().unique().sort_values()
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    calendar = calendar[(calendar >= start) & (calendar <= end)]
    if calendar.empty or snapshots.empty:
        return _empty_membership()

    panel = snapshots.copy()
    panel["snapshot_date"] = pd.to_datetime(panel["snapshot_date"], errors="coerce")
    panel["symbol"] = panel["symbol"].map(normalize_symbol)
    panel = panel.loc[panel["snapshot_date"].notna() & panel["symbol"].notna()].copy()
    if panel.empty:
        return _empty_membership()

    effective_rows: list[tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame]] = []
    for snapshot_date, group in panel.groupby("snapshot_date", sort=True):
        effective_date = _effective_date(
            snapshot_date=pd.Timestamp(snapshot_date),
            full_calendar=pd.DatetimeIndex(pd.to_datetime(trading_calendar)).dropna().unique().sort_values(),
            information_lag_sessions=information_lag_sessions,
        )
        if effective_date is None:
            continue
        effective_rows.append((pd.Timestamp(snapshot_date), effective_date, group.copy()))

    if not effective_rows:
        return _empty_membership()

    records: list[pd.DataFrame] = []
    for index, (snapshot_date, effective_date, group) in enumerate(effective_rows):
        next_effective = effective_rows[index + 1][1] if index + 1 < len(effective_rows) else None
        active_dates = calendar[calendar >= effective_date]
        if next_effective is not None:
            active_dates = active_dates[active_dates < next_effective]
        if active_dates.empty:
            continue

        member_rows = _membership_rows_for_dates(group, active_dates, snapshot_date)
        records.append(member_rows)

    if not records:
        return _empty_membership()

    result = pd.concat(records, ignore_index=True)
    return result.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)


def _effective_date(
    snapshot_date: pd.Timestamp,
    full_calendar: pd.DatetimeIndex,
    information_lag_sessions: int,
) -> pd.Timestamp | None:
    if information_lag_sessions == 0:
        eligible = full_calendar[full_calendar >= snapshot_date]
    else:
        eligible = full_calendar[full_calendar > snapshot_date]
    if len(eligible) <= max(information_lag_sessions - 1, 0):
        return None
    return pd.Timestamp(eligible[max(information_lag_sessions - 1, 0)])


def _membership_rows_for_dates(
    group: pd.DataFrame,
    active_dates: pd.DatetimeIndex,
    snapshot_date: pd.Timestamp,
) -> pd.DataFrame:
    group = group.copy()
    group["market_cap"] = (
        group["total_market_cap"]
        if "total_market_cap" in group.columns
        else group.get("free_float_market_cap", pd.Series(index=group.index, dtype=float))
    )

    base = group.loc[:, [column for column in ("symbol", "industry", "market_cap", "index_weight") if column in group.columns]]
    for column in ("industry", "market_cap", "index_weight"):
        if column not in base.columns:
            base[column] = pd.NA

    repeated = []
    for date in active_dates:
        rows = base.copy()
        rows.insert(0, "date", pd.Timestamp(date))
        rows["is_member"] = True
        rows["source_snapshot_date"] = snapshot_date
        repeated.append(rows)

    result = pd.concat(repeated, ignore_index=True)
    return result.loc[
        :,
        ["date", "symbol", "is_member", "source_snapshot_date", "industry", "market_cap", "index_weight"],
    ]


def _empty_membership() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "date",
            "symbol",
            "is_member",
            "source_snapshot_date",
            "industry",
            "market_cap",
            "index_weight",
        ]
    )
