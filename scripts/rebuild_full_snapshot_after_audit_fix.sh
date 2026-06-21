#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${ASHARE_DATA_ROOT:-}" ]]; then
  echo "ASHARE_DATA_ROOT must point to the persistent data root." >&2
  exit 1
fi

DATA_ROOT="${ASHARE_DATA_ROOT%/}"
LOG_DIR="${DATA_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/rebuild_full_snapshot_after_audit_fix_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

RAW_ROOT="${DATA_ROOT}/raw/baostock/full_v1"
UNIVERSE_ROOT="${DATA_ROOT}/raw/baostock/historical_universe"
STAGING_PROCESSED="${DATA_ROOT}/processed/baostock_full_v1_audit_repair"
STAGING_ARTIFACTS="${DATA_ROOT}/artifacts/full_snapshot_v1_audit_repair"

echo "Rebuilding derived universe and processed snapshot without downloading."
echo "Raw root: ${RAW_ROOT}"
echo "Universe root: ${UNIVERSE_ROOT}"
echo "Staging processed: ${STAGING_PROCESSED}"
echo "Staging artifacts: ${STAGING_ARTIFACTS}"

if [[ ! -d "${RAW_ROOT}/prices" ]]; then
  echo "Raw cache not found: ${RAW_ROOT}/prices" >&2
  exit 1
fi
if [[ ! -f "${UNIVERSE_ROOT}/snapshots.parquet" ]]; then
  echo "Historical universe snapshots not found: ${UNIVERSE_ROOT}/snapshots.parquet" >&2
  exit 1
fi

python -m pip install -e ".[dev,real-data,baostock]"
pytest -q

python -m ashare_factor_lab.cli rebuild-universe-derived \
  --universe-root "${UNIVERSE_ROOT}" \
  --start-date 20140101 \
  --end-date 20251231 \
  --force

rm -rf "${STAGING_PROCESSED}" "${STAGING_ARTIFACTS}"
python -m ashare_factor_lab.cli build-full-snapshot \
  --raw-root "${RAW_ROOT}" \
  --universe-root "${UNIVERSE_ROOT}" \
  --output "${STAGING_PROCESSED}"

python -m ashare_factor_lab.cli audit-full-snapshot \
  --input "${STAGING_PROCESSED}" \
  --output "${STAGING_ARTIFACTS}"

if [[ ! -f "${STAGING_PROCESSED}/metadata/FROZEN" ]]; then
  echo "Audit did not produce FROZEN marker. Original processed directory was not touched." >&2
  exit 1
fi

echo "Staging audit repair completed successfully."
echo "Review ${STAGING_PROCESSED} and ${STAGING_ARTIFACTS}; promote manually only after verification."
