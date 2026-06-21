"""Deterministic synthetic market data for local demos and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_factor_lab.data.schema import assert_panel_schema, canonicalize_panel


def generate_synthetic_panel(
    n_symbols: int = 20,
    n_days: int = 260,
    seed: int = 42,
    start_date: str = "2020-01-02",
) -> pd.DataFrame:
    """Generate a deterministic long-format OHLCV panel."""

    if n_symbols <= 0:
        raise ValueError("n_symbols must be positive")
    if n_days <= 0:
        raise ValueError("n_days must be positive")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)
    symbols = [f"{index:06d}" for index in range(1, n_symbols + 1)]
    records: list[dict[str, object]] = []

    for symbol in symbols:
        initial_price = rng.uniform(8.0, 80.0)
        close_returns = rng.normal(loc=0.0002, scale=0.018, size=n_days)
        close = initial_price * np.exp(np.cumsum(close_returns))
        overnight_returns = rng.normal(loc=0.0, scale=0.006, size=n_days)
        previous_close = np.concatenate(([initial_price], close[:-1]))
        open_ = previous_close * np.exp(overnight_returns)

        high_spread = rng.uniform(0.0005, 0.025, size=n_days)
        low_spread = rng.uniform(0.0005, 0.025, size=n_days)
        high = np.maximum(open_, close) * (1.0 + high_spread)
        low = np.minimum(open_, close) * (1.0 - low_spread)

        volume = rng.integers(10_000, 5_000_000, size=n_days, endpoint=False).astype(np.int64)
        is_tradable = rng.random(n_days) >= 0.02

        if bool(is_tradable.all()):
            is_tradable[int(rng.integers(0, n_days))] = False

        volume = np.where(is_tradable, volume, 0)
        amount = np.where(is_tradable, volume * close, 0.0)

        for row_index, date in enumerate(dates):
            records.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": float(round(open_[row_index], 6)),
                    "high": float(round(high[row_index], 6)),
                    "low": float(round(low[row_index], 6)),
                    "close": float(round(close[row_index], 6)),
                    "volume": int(volume[row_index]),
                    "amount": float(round(amount[row_index], 6)),
                    "is_tradable": bool(is_tradable[row_index]),
                }
            )

    panel = canonicalize_panel(pd.DataFrame.from_records(records))
    assert_panel_schema(panel)
    return panel
