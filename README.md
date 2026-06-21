# A-Share Factor Lab

This repository builds a deterministic, CPU-friendly foundation for A-share cross-sectional factor research with explicit data contracts, dynamic universe construction, validation, source diagnostics, and audit artifacts.

## Current Status

Status: `Real-data medium pilot complete; full frozen research snapshot pending`.

Phase 1 is complete: schema, validation, deterministic synthetic demo data, local CSV/Parquet providers, and tests.

Phase 2A code and offline tests are complete. The AKShare/CNI `399311` attempt was abandoned because the CNI historical constituent data available in this runtime was not cutoff-safe for the `2025-12-31` research boundary. The project must not use 2026 constituents for 2023-2025, because that would introduce look-ahead bias.

Phase 2A-R selected Baostock HS300 + CSI500 dynamic union as the current recovery path. A 20-symbol Baostock mini-pilot for 2024-2025 completed successfully with real downloaded data.

Phase 2B-1 completed a 100-symbol, 2014-2025 Baostock medium pilot with 281121 real market rows and 0 audit errors. The medium pilot is a long-horizon data stability validation sample, not a formal research sample.

The formal stock universe is the historical dynamic HS300 + CSI500 union. The formal research cutoff date is `2025-12-31`. The next step is to complete the full frozen research snapshot before starting any factor research.

There is no alpha, factor return, strategy return, portfolio result, machine learning result, or backtest result in this repository.

The formal target research range remains:

- 2014: factor warm-up period
- 2015-2020: training period
- 2021-2022: validation period
- 2023-2025: sealed test period

## Data Sources

Synthetic data is used only for tests and local plumbing demos. Investment research conclusions must come from frozen, audited real-data snapshots.

Current real-data source policy:

- CNI/AKShare `399311`: abandoned for the main universe unless a future probe proves cutoff-safe historical constituents.
- Baostock: current selected universe source, using monthly HS300 + CSI500 union snapshots.
- Raw prices are used for execution-style price levels.
- Adjusted prices are stored separately for future return/factor calculations.
- Public data is not an execution-grade vendor feed.

## Install

```bash
python -m pip install -e ".[dev,real-data,baostock]"
```

## Test

```bash
pytest -q
```

## Synthetic Demo

```bash
python -m ashare_factor_lab.cli generate-demo --output artifacts/demo
```

## Source Probes

```bash
python -m ashare_factor_lab.cli probe-cni-universe \
  --index-code 399311 \
  --cutoff-date 20251231 \
  --output artifacts/provider_probe/cni

python -m ashare_factor_lab.cli probe-real-sources \
  --start-date 20240101 \
  --end-date 20251231 \
  --output artifacts/provider_probe
```

## Mini-Pilot

```bash
python -m ashare_factor_lab.cli download-baostock-mini-pilot \
  --start-date 20240101 \
  --end-date 20251231 \
  --max-symbols 20 \
  --output data/raw/baostock/mini_pilot

python -m ashare_factor_lab.cli explain-nonmember-rows \
  --market-panel data/processed/baostock_mini_pilot/market_panel.parquet \
  --universe data/processed/baostock_mini_pilot/universe_daily.parquet \
  --output artifacts/nonmember_analysis

python -m ashare_factor_lab.cli audit-real \
  --input data/processed/baostock_mini_pilot/market_panel.parquet \
  --universe data/processed/baostock_mini_pilot/universe_daily.parquet \
  --output artifacts/real_data_mini_pilot
```

## Historical Universe And Medium Pilot

```bash
python -m ashare_factor_lab.cli build-historical-universe \
  --start-date 20140101 \
  --end-date 20251231 \
  --output data/raw/baostock/historical_universe

python -m ashare_factor_lab.cli download-baostock-medium-pilot \
  --start-date 20140101 \
  --end-date 20251231 \
  --max-symbols 100 \
  --output data/raw/baostock/medium_pilot

python -m ashare_factor_lab.cli audit-real \
  --input data/processed/baostock_medium_pilot/market_panel.parquet \
  --universe data/processed/baostock_medium_pilot/universe_daily.parquet \
  --eligibility data/processed/baostock_medium_pilot/eligibility_daily.parquet \
  --output artifacts/real_data_medium_pilot
```

Re-running the Baostock pilot commands resumes from per-symbol cached parquet files and rewrites only missing or corrupted symbol files.

## Full Snapshot Smoke Test

This local command validates resumable full-download plumbing without running the full 1638-symbol dataset:

```bash
python -m ashare_factor_lab.cli download-baostock-full \
  --start-date 20140101 \
  --end-date 20251231 \
  --universe data/raw/baostock/historical_universe \
  --output data/raw/baostock/full_v1 \
  --stop-after-symbols 5
```

The complete full snapshot should be run on a persistent Linux instance:

```bash
export ASHARE_DATA_ROOT=/path/to/persistent-disk/ashare-data
bash scripts/run_full_snapshot.sh
```

Raw and processed real data under `data/raw/` and `data/processed/` are ignored by Git. Commit only code, tests, configuration, documentation, and compact audit artifacts.
