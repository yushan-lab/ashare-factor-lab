#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${ASHARE_DATA_ROOT:-}" ]]; then
  echo "ASHARE_DATA_ROOT must point to a persistent data directory" >&2
  exit 2
fi

DATA_ROOT="$(python - <<'PY'
import os
from pathlib import Path
print(Path(os.environ["ASHARE_DATA_ROOT"]).expanduser().resolve())
PY
)"

case "${DATA_ROOT}" in
  /tmp/*|/var/tmp/*)
    echo "ASHARE_DATA_ROOT appears to be temporary storage: ${DATA_ROOT}" >&2
    exit 2
    ;;
esac

mkdir -p "${DATA_ROOT}/logs" "${DATA_ROOT}/raw/baostock" "${DATA_ROOT}/processed" "${DATA_ROOT}/artifacts"
LOG_DIR="${DATA_ROOT}/logs"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="${LOG_DIR}/full_snapshot_${STAMP}.log"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "Data root: ${DATA_ROOT}"
echo "Log file: ${LOG_FILE}"

python -m pip install -U pip
python -m pip install -e ".[dev,real-data,baostock]"
pytest -q

python -m ashare_factor_lab.cli build-historical-universe \
  --start-date 20140101 \
  --end-date 20251231 \
  --output "${DATA_ROOT}/raw/baostock/historical_universe"

python -m ashare_factor_lab.cli download-baostock-full \
  --start-date 20140101 \
  --end-date 20251231 \
  --universe "${DATA_ROOT}/raw/baostock/historical_universe" \
  --output "${DATA_ROOT}/raw/baostock/full_v1" \
  --resume

python -m ashare_factor_lab.cli build-full-snapshot \
  --raw-root "${DATA_ROOT}/raw/baostock/full_v1" \
  --universe-root "${DATA_ROOT}/raw/baostock/historical_universe" \
  --output "${DATA_ROOT}/processed/baostock_full_v1"

python -m ashare_factor_lab.cli audit-full-snapshot \
  --input "${DATA_ROOT}/processed/baostock_full_v1" \
  --output "${DATA_ROOT}/artifacts/full_snapshot_v1"

python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["ASHARE_DATA_ROOT"]).expanduser().resolve()
manifest_path = root / "processed" / "baostock_full_v1" / "metadata" / "freeze_manifest.json"
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(json.dumps({
        "dataset_id": manifest.get("dataset_id"),
        "real_data": manifest.get("real_data"),
        "research_cutoff": manifest.get("research_cutoff"),
        "symbol_master_count": manifest.get("symbol_master_count"),
        "successful_symbol_count": manifest.get("successful_symbol_count"),
        "failed_symbol_count": manifest.get("failed_symbol_count"),
        "audit_summary": manifest.get("audit_summary"),
    }, indent=2, ensure_ascii=False))
else:
    raise SystemExit("freeze_manifest.json was not created")
PY
