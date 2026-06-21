from __future__ import annotations

import pandas as pd
import pytest

from ashare_factor_lab.data.providers.baostock_provider import (
    BaostockProvider,
    BaostockResultError,
)


class FakeLoginFailureModule:
    __version__ = "0.9.9"

    def login(self):
        return type("Result", (), {"error_code": "1", "error_msg": "denied"})()


class FakeQueryFailureModule:
    __version__ = "0.9.9"

    def login(self):
        return type("Result", (), {"error_code": "0", "error_msg": ""})()

    def logout(self):
        return None

    def query_trade_dates(self, start_date: str, end_date: str):
        return FakeResult(error_code="2", error_msg="bad request", fields=["date"], rows=[])


class FakeResult:
    def __init__(self, error_code: str, error_msg: str, fields: list[str], rows: list[list[str]]):
        self.error_code = error_code
        self.error_msg = error_msg
        self.fields = fields
        self._rows = rows
        self._index = -1

    def next(self) -> bool:
        self._index += 1
        return self._index < len(self._rows)

    def get_row_data(self) -> list[str]:
        return self._rows[self._index]


def test_baostock_login_failure_raises() -> None:
    provider = BaostockProvider(module=FakeLoginFailureModule())

    with pytest.raises(BaostockResultError, match="login failed"):
        with provider.session():
            pass


def test_baostock_error_code_nonzero_raises() -> None:
    provider = BaostockProvider(module=FakeQueryFailureModule())

    with provider.session():
        with pytest.raises(BaostockResultError, match="bad request"):
            provider.trade_dates("2024-01-01", "2024-01-31")


def test_baostock_empty_result_raises() -> None:
    provider = BaostockProvider(module=FakeQueryFailureModule())
    result = FakeResult(error_code="0", error_msg="", fields=["date"], rows=[])

    with pytest.raises(BaostockResultError, match="empty"):
        provider._result_to_frame(result, endpoint="x", allow_empty=False)
