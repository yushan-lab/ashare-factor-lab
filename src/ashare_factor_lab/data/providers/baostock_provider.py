"""Safe Baostock wrapper."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import pandas as pd


class BaostockResultError(RuntimeError):
    """Raised when Baostock returns a non-zero code or unusable result."""


@dataclass
class BaostockProvider:
    module: Any | None = None

    def __post_init__(self) -> None:
        if self.module is None:
            import baostock as bs  # noqa: PLC0415

            self.module = bs

    @property
    def version(self) -> str:
        return str(getattr(self.module, "__version__", "unknown"))

    @contextmanager
    def session(self) -> Iterator["BaostockProvider"]:
        login_result = self.module.login()
        if getattr(login_result, "error_code", "") != "0":
            raise BaostockResultError(f"login failed: {getattr(login_result, 'error_msg', '')}")
        try:
            yield self
        finally:
            logout = getattr(self.module, "logout", None)
            if logout is not None:
                logout()

    def trade_dates(self, start_date: str, end_date: str) -> pd.DataFrame:
        result = self.module.query_trade_dates(start_date=_fmt(start_date), end_date=_fmt(end_date))
        return self._result_to_frame(result, endpoint="query_trade_dates", allow_empty=False)

    def hs300_stocks(self, date: str) -> pd.DataFrame:
        result = self.module.query_hs300_stocks(date=_fmt(date))
        return self._result_to_frame(result, endpoint="query_hs300_stocks", allow_empty=False)

    def zz500_stocks(self, date: str) -> pd.DataFrame:
        result = self.module.query_zz500_stocks(date=_fmt(date))
        return self._result_to_frame(result, endpoint="query_zz500_stocks", allow_empty=False)

    def stock_industry(self, date: str) -> pd.DataFrame:
        result = self.module.query_stock_industry(date=_fmt(date))
        return self._result_to_frame(result, endpoint="query_stock_industry", allow_empty=True)

    def stock_basic(self) -> pd.DataFrame:
        result = self.module.query_stock_basic()
        return self._result_to_frame(result, endpoint="query_stock_basic", allow_empty=False)

    def history(self, code: str, start_date: str, end_date: str, adjustflag: str) -> pd.DataFrame:
        fields = (
            "date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,"
            "tradestatus,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM,isST"
        )
        result = self.module.query_history_k_data_plus(
            code,
            fields,
            start_date=_fmt(start_date),
            end_date=_fmt(end_date),
            frequency="d",
            adjustflag=adjustflag,
        )
        return self._result_to_frame(result, endpoint="query_history_k_data_plus", allow_empty=False)

    def _result_to_frame(self, result: Any, endpoint: str, allow_empty: bool) -> pd.DataFrame:
        if getattr(result, "error_code", "") != "0":
            raise BaostockResultError(f"{endpoint} failed: {getattr(result, 'error_msg', '')}")
        fields = list(getattr(result, "fields", []) or [])
        if not fields:
            raise BaostockResultError(f"{endpoint} returned no fields")
        rows: list[list[str]] = []
        while result.next():
            rows.append(result.get_row_data())
        if not rows and not allow_empty:
            raise BaostockResultError(f"{endpoint} returned empty result")
        return pd.DataFrame(rows, columns=fields)


def _fmt(date: str) -> str:
    text = str(date)
    if "-" in text:
        return text
    return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
