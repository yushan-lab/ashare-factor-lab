# Data Directory

`data/raw/` and `data/processed/` are intentionally ignored by Git because they may contain full public-market data snapshots.

## Current Real Data Source

- Universe provider: Baostock
- Universe: monthly HS300 + CSI500 dynamic union
- Snapshot rule: each month-end snapshot is effective from the next trading day
- Price provider: Baostock `query_history_k_data_plus`
- Raw adjustment flag: `adjustflag="3"` unadjusted
- Adjusted price flag: `adjustflag="1"` post-adjusted / hfq, as recorded in the project probe

The earlier AKShare/CNI `399311` source was abandoned for the main universe because the observed historical constituent data was not cutoff-safe for `2025-12-31`.

## Market Panel Fields

- `date`: pandas `datetime64[ns]`
- `symbol`: six-character A-share code
- `open`, `high`, `low`, `close`: unadjusted prices
- `preclose`: unadjusted previous close from Baostock
- `adj_open`, `adj_high`, `adj_low`, `adj_close`: post-adjusted prices
- `volume`: shares
- `amount`: RMB yuan
- `turnover_rate`: decimal fraction, not percent
- `tradestatus`: Baostock trading status
- `is_st`: Baostock ST flag
- `pct_change`: decimal fraction, not percent
- `pe_ttm`, `pb_mrq`, `ps_ttm`, `pcf_ncf_ttm`: Baostock valuation fields when available
- `is_tradable`: row-level quote/trading flag from source-normalized data
- `source`: `baostock`

## Eligibility Fields

- `is_member`: symbol is in the active daily universe
- `source_snapshot_date`: source month-end snapshot that produced the membership row
- `constituent_source`: `hs300`, `csi500`, or `both`
- `has_valid_quote`: raw OHLC are finite positive and both `volume` and `amount` are positive
- `is_market_open_for_symbol`: `tradestatus == 1` and `has_valid_quote`
- `eligible_for_signal`: active member, open/valid quote, and not ST
- `can_buy_base`: same as `eligible_for_signal`
- `can_sell_base`: open/valid quote; does not require current membership and does not exclude ST
- `exclusion_reason`: compact reason for signal exclusion

`can_buy_base` and `can_sell_base` do not yet include limit-up/limit-down, auction, liquidity, order-book, or order-matching constraints.

## Limitations

The public Baostock and AKShare data used here is not an execution-grade vendor feed. Current artifacts validate data plumbing and auditability only. This repository does not claim alpha, strategy returns, transaction-cost realism, or production trading readiness.
