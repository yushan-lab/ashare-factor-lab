from __future__ import annotations

from pathlib import Path


def test_rebuild_script_uses_staging_and_never_downloads() -> None:
    script = Path("scripts/rebuild_full_snapshot_after_audit_fix.sh").read_text(encoding="utf-8")

    assert "download-baostock-full" not in script
    assert "download-real" not in script
    assert "STAGING_PROCESSED" in script
    assert "audit-full-snapshot" in script
    assert "rebuild-universe-derived" in script
