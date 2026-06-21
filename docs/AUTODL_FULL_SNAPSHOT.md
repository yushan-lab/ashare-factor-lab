# AutoDL Full Snapshot Runbook

Use this runbook on a persistent Linux instance with enough disk and network stability to finish the 1638-symbol historical download.

The dataset ID is fixed:

`baostock_hs300_csi500_2014_2025_v1`

## Commands

```bash
export ASHARE_DATA_ROOT=/path/to/persistent-disk/ashare-data
bash scripts/run_full_snapshot.sh
```

The script:

- installs `.[dev,real-data,baostock]`;
- runs `pytest -q`;
- builds or refreshes the historical Baostock HS300 + CSI500 universe;
- resumes the full Baostock download into `$ASHARE_DATA_ROOT/raw/baostock/full_v1`;
- builds the processed snapshot in `$ASHARE_DATA_ROOT/processed/baostock_full_v1`;
- audits the snapshot into `$ASHARE_DATA_ROOT/artifacts/full_snapshot_v1`;
- writes logs under `$ASHARE_DATA_ROOT/logs`;
- does not delete valid existing caches.

## Resume

Re-run the same command. The downloader reads `manifests/progress.json`, skips valid per-symbol raw/adjusted parquet files, and continues missing or corrupted files.

## Safety

Do not use synthetic fallback. Do not use current constituents to backfill history. Do not change the research cutoff date `2025-12-31`.

The `FROZEN` marker is written only by `audit-full-snapshot` when the audit has zero errors and member-session quote and adjusted-price coverage are both at least 99%.
