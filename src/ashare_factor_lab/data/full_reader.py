"""Read partitioned full-snapshot parquet datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds


def load_market_panel(
    root: Path,
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: list[str] | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    dataset_path = Path(root) / "market_panel"
    dataset = ds.dataset(dataset_path, format="parquet", partitioning="hive")
    filters = None
    if start_date is not None:
        filters = _and(filters, pc.field("date") >= pd.Timestamp(start_date))
    if end_date is not None:
        filters = _and(filters, pc.field("date") <= pd.Timestamp(end_date))
    if symbols is not None:
        filters = _and(filters, pc.field("symbol").isin([str(symbol).zfill(6) for symbol in symbols]))
    table = dataset.to_table(columns=columns, filter=filters)
    return table.to_pandas().sort_values([column for column in ["date", "symbol"] if column in table.column_names]).reset_index(drop=True)


def _and(left, right):
    return right if left is None else left & right
