from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.eligibility import build_daily_eligibility


def test_nonmember_row_is_not_signal_eligible_but_can_sell_after_exit() -> None:
    market = _market(
        [
            ("2024-01-02", "000001", 1, 0, 100.0, 1000.0),
            ("2024-01-03", "000001", 1, 0, 100.0, 1000.0),
        ]
    )
    universe = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02"]),
            "symbol": ["000001"],
            "is_member": [True],
            "source_snapshot_date": pd.to_datetime(["2023-12-29"]),
            "constituent_source": ["hs300"],
        }
    )

    eligibility = build_daily_eligibility(market, universe).set_index(["date", "symbol"])
    exited = eligibility.loc[(pd.Timestamp("2024-01-03"), "000001")]

    assert bool(exited["is_member"]) is False
    assert bool(exited["eligible_for_signal"]) is False
    assert bool(exited["can_buy_base"]) is False
    assert bool(exited["can_sell_base"]) is True


def test_st_stock_is_not_signal_eligible_but_can_sell_when_open() -> None:
    market = _market([("2024-01-02", "000002", 1, 1, 100.0, 1000.0)])
    universe = _universe("2024-01-02", "000002")

    row = build_daily_eligibility(market, universe).iloc[0]

    assert bool(row["is_st"]) is True
    assert bool(row["eligible_for_signal"]) is False
    assert bool(row["can_buy_base"]) is False
    assert bool(row["can_sell_base"]) is True


def test_suspended_stock_cannot_buy_or_sell() -> None:
    market = _market([("2024-01-02", "000003", 0, 0, 0.0, 0.0)])
    universe = _universe("2024-01-02", "000003")

    row = build_daily_eligibility(market, universe).iloc[0]

    assert bool(row["has_valid_quote"]) is False
    assert bool(row["is_market_open_for_symbol"]) is False
    assert bool(row["can_buy_base"]) is False
    assert bool(row["can_sell_base"]) is False


def _market(rows: list[tuple[str, str, int, int, float, float]]) -> pd.DataFrame:
    records = []
    for date, symbol, tradestatus, is_st, volume, amount in rows:
        records.append(
            {
                "date": pd.Timestamp(date),
                "symbol": symbol,
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": 10.5,
                "volume": volume,
                "amount": amount,
                "tradestatus": tradestatus,
                "is_st": is_st,
                "source": "baostock",
            }
        )
    return pd.DataFrame.from_records(records)


def _universe(date: str, symbol: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [pd.Timestamp(date)],
            "symbol": [symbol],
            "is_member": [True],
            "source_snapshot_date": [pd.Timestamp("2023-12-29")],
            "constituent_source": ["csi500"],
        }
    )
