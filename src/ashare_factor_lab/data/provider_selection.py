"""Deterministic real-data provider selection rules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ashare_factor_lab.data.manifest import write_json


def select_real_data_provider(
    cni_probe: dict[str, Any],
    baostock_probe: dict[str, Any],
) -> dict[str, Any]:
    if cni_probe.get("cni_usable") is True:
        selected = "akshare_cni"
        status = "selected"
        reason = "CNI provides a cutoff-safe complete snapshot or verified reconstruction."
    elif (
        baostock_probe.get("baostock_usable") is True
        and baostock_probe.get("has_2023_01_universe") is True
        and baostock_probe.get("has_2025_12_universe") is True
        and baostock_probe.get("has_sample_price") is True
    ):
        selected = "baostock_hs300_csi500"
        status = "selected"
        reason = "CNI unusable; Baostock returned endpoint probes and sample price data."
    else:
        selected = None
        status = "manual_runtime_required"
        reason = "No provider passed the source-selection probe."
    return {
        "selected_universe_provider": selected,
        "selected_price_provider": "baostock" if selected == "baostock_hs300_csi500" else None,
        "status": status,
        "reason": reason,
        "cni_failure_reason": cni_probe.get("failure_reason"),
        "baostock_error": baostock_probe.get("error"),
    }


def write_provider_decision(output: Path, decision: dict[str, Any]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "provider_decision.json", decision)
    (output / "provider_decision.md").write_text(
        "\n".join(
            [
                "# Provider Decision",
                "",
                f"- selected_universe_provider: {decision.get('selected_universe_provider')}",
                f"- selected_price_provider: {decision.get('selected_price_provider')}",
                f"- status: {decision.get('status')}",
                f"- reason: {decision.get('reason')}",
                "",
                "```json",
                json.dumps(decision, indent=2, ensure_ascii=False),
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
