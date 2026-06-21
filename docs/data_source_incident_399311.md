# Data Source Incident: CNI 399311 Historical Constituents

Execution time: 2026-06-21 Asia/Shanghai

AKShare version: 1.18.64

Requested interface:

- `ak.index_detail_hist_cni(symbol="399311")`

Observed result:

- Returned rows: 1000
- Normalized earliest `snapshot_date`: 2026-05-29
- Normalized latest `snapshot_date`: 2026-05-29
- Requested research cutoff: 2025-12-31

Why this is a problem:

The Phase 2A pilot research window is 2023-01-01 to 2025-12-31. A constituent snapshot dated 2026-05-29 is not known as of any 2023-2025 trading date. Using it to choose or expand the pilot stock pool would leak future index membership information into the historical panel.

Why the program failed instead of continuing:

The downloader requires a constituent snapshot with `snapshot_date <= cutoff_date` or a verified reconstruction from a legal initial snapshot plus unambiguous adjustment records. The observed AKShare/CNI historical sample response did not satisfy that requirement. The program therefore raised `no_universe_snapshot_on_or_before_cutoff`, wrote a failure report, and did not download stock prices under a contaminated stock pool.

Follow-up in Phase 2A-R:

- Probe `ak.index_all_cni()`.
- Probe `ak.index_detail_hist_cni(symbol="399311")`.
- Probe `ak.index_detail_hist_adjust_cni(symbol="399311")`.
- If CNI cannot provide a cutoff-safe full history, evaluate Baostock HS300 + CSI500 dynamic union as a fallback universe.
