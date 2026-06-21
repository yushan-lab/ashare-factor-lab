from __future__ import annotations

import pandas as pd

from ashare_factor_lab.data.schema import assert_panel_schema
from ashare_factor_lab.data.synthetic import generate_synthetic_panel
from ashare_factor_lab.data.validation import validate_panel


def test_synthetic_same_seed_is_exactly_reproducible() -> None:
    first = generate_synthetic_panel(n_symbols=5, n_days=10, seed=123)
    second = generate_synthetic_panel(n_symbols=5, n_days=10, seed=123)

    pd.testing.assert_frame_equal(first, second)


def test_synthetic_different_seed_changes_data() -> None:
    first = generate_synthetic_panel(n_symbols=5, n_days=10, seed=123)
    second = generate_synthetic_panel(n_symbols=5, n_days=10, seed=124)

    assert not first.equals(second)


def test_synthetic_panel_passes_schema() -> None:
    panel = generate_synthetic_panel(n_symbols=5, n_days=10, seed=123)

    assert_panel_schema(panel)


def test_synthetic_panel_has_no_validation_errors() -> None:
    panel = generate_synthetic_panel(n_symbols=5, n_days=10, seed=123)

    errors = [issue for issue in validate_panel(panel) if issue.severity == "error"]

    assert errors == []


def test_synthetic_nontradable_rows_have_zero_volume_and_amount() -> None:
    panel = generate_synthetic_panel(n_symbols=10, n_days=40, seed=42)
    nontradable = panel.loc[~panel["is_tradable"]]

    assert not nontradable.empty
    assert (nontradable["volume"] == 0).all()
    assert (nontradable["amount"] == 0).all()
