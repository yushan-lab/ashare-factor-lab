"""Data contracts, validation, and local providers."""

from __future__ import annotations

from ashare_factor_lab.data.schema import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    assert_panel_schema,
    canonicalize_panel,
)
from ashare_factor_lab.data.synthetic import generate_synthetic_panel
from ashare_factor_lab.data.universe import expand_membership, select_pilot_symbols
from ashare_factor_lab.data.validation import (
    ValidationIssue,
    raise_on_errors,
    validate_panel,
)

__all__ = [
    "OPTIONAL_COLUMNS",
    "REQUIRED_COLUMNS",
    "ValidationIssue",
    "assert_panel_schema",
    "canonicalize_panel",
    "expand_membership",
    "generate_synthetic_panel",
    "raise_on_errors",
    "select_pilot_symbols",
    "validate_panel",
]
