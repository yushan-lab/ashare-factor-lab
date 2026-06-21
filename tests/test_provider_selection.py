from __future__ import annotations

from ashare_factor_lab.data.provider_selection import select_real_data_provider


def test_selects_cni_when_usable() -> None:
    decision = select_real_data_provider(
        cni_probe={"cni_usable": True},
        baostock_probe={"baostock_usable": True},
    )

    assert decision["selected_universe_provider"] == "akshare_cni"


def test_selects_baostock_when_cni_unusable_and_baostock_ok() -> None:
    decision = select_real_data_provider(
        cni_probe={"cni_usable": False},
        baostock_probe={
            "baostock_usable": True,
            "has_2023_01_universe": True,
            "has_2025_12_universe": True,
            "has_sample_price": True,
        },
    )

    assert decision["selected_universe_provider"] == "baostock_hs300_csi500"


def test_manual_runtime_when_no_provider_is_usable() -> None:
    decision = select_real_data_provider(
        cni_probe={"cni_usable": False},
        baostock_probe={"baostock_usable": False},
    )

    assert decision["selected_universe_provider"] is None
    assert decision["status"] == "manual_runtime_required"
