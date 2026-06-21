from __future__ import annotations

import pandas as pd
import pytest

from ashare_factor_lab.data.providers.local import LocalCSVProvider, LocalParquetProvider
from ashare_factor_lab.data.synthetic import generate_synthetic_panel


def test_parquet_provider_roundtrip_preserves_key_data(tmp_path) -> None:
    panel = generate_synthetic_panel(n_symbols=3, n_days=8, seed=7)
    path = tmp_path / "panel.parquet"
    panel.to_parquet(path, index=False)

    loaded = LocalParquetProvider(path).load()

    pd.testing.assert_frame_equal(loaded, panel)


def test_provider_date_filtering_is_inclusive(tmp_path) -> None:
    panel = generate_synthetic_panel(n_symbols=3, n_days=8, seed=7)
    path = tmp_path / "panel.parquet"
    panel.to_parquet(path, index=False)
    unique_dates = panel["date"].drop_duplicates().sort_values().reset_index(drop=True)

    loaded = LocalParquetProvider(path).load(
        start_date=unique_dates.iloc[2],
        end_date=unique_dates.iloc[4],
    )

    assert loaded["date"].min() == unique_dates.iloc[2]
    assert loaded["date"].max() == unique_dates.iloc[4]
    assert len(loaded) == 3 * 3


def test_provider_symbol_filtering(tmp_path) -> None:
    panel = generate_synthetic_panel(n_symbols=4, n_days=5, seed=7)
    path = tmp_path / "panel.parquet"
    panel.to_parquet(path, index=False)

    loaded = LocalParquetProvider(path).load(symbols=["000002", "000004"])

    assert loaded["symbol"].drop_duplicates().tolist() == ["000002", "000004"]


def test_csv_provider_loads_and_validates_panel(tmp_path) -> None:
    panel = generate_synthetic_panel(n_symbols=2, n_days=4, seed=7)
    path = tmp_path / "panel.csv"
    panel.to_csv(path, index=False)

    loaded = LocalCSVProvider(path).load()

    assert len(loaded) == len(panel)
    assert loaded["symbol"].drop_duplicates().tolist() == ["000001", "000002"]


def test_local_provider_raises_for_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        LocalParquetProvider(tmp_path / "missing.parquet").load()
