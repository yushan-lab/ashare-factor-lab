# Mini-Pilot Result

Status: superseded by the 100-symbol medium pilot. This document is retained as historical evidence of the first real-data pilot.

- Provider: Baostock
- Provider version: `00.9.20`
- Universe: HS300 + CSI500 dynamic union
- Price source: Baostock `query_history_k_data_plus`
- Symbols: 20
- Rows: 9700
- Date range: 2024-01-02 to 2025-12-31
- Duplicate date-symbol rows: 0
- Audit errors: 0
- Audit warnings: 0
- Non-member price rows: 1222
- Cross-source validation: incomplete in Phase 2A-R because AKShare/Eastmoney requests returned `RemoteDisconnected`

The 1222 non-member rows are investigated by Phase 2B-1 through `explain-nonmember-rows`. They are not treated as automatically signal eligible.

Current limitations:

- Mini-pilot is a data-engineering validation sample, not a formal research sample.
- Public data is not an execution-grade vendor feed.
- `can_buy_base` and `can_sell_base` do not include limit-up/limit-down or order-matching constraints.
- No alpha, factor return, portfolio result, machine learning result, or backtest result exists.
