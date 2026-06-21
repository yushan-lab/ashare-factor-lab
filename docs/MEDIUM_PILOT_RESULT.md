# Medium Pilot Result

Status: real-data medium pilot complete; full frozen research snapshot pending.

- Universe provider: Baostock HS300 + CSI500 dynamic union
- Provider version: `00.9.20`
- Historical snapshot count: 146
- Unique snapshot hash count: 39
- Historical ever-member symbols: 1638
- Medium pilot symbols: 100
- Market rows: 281121
- Date range: 2014-01-02 to 2025-12-31
- Eligibility rows: 281121
- `eligible_for_signal` rows: 156443
- `can_buy_base` rows: 156443
- `can_sell_base` rows: 269161
- ST rows: 10337
- Suspension rows: 11960
- Audit result: 0 errors, 0 warnings
- Download time: 935.6 seconds for first 100-symbol medium run; 23.6 seconds for cache repair rerun
- Raw medium pilot size: 32293558 bytes
- Processed medium pilot size: 28372105 bytes
- Audit artifact size: 674697 bytes
- Cross-source result: `failed` under exact-volume rule, with close match rate 1.0, volume exact match rate 0.9, and amount median relative error `2.43e-08`

The medium pilot is a long-range data engineering validation sample. It is not a formal research sample and contains no alpha, factor return, strategy return, portfolio result, machine learning result, or backtest result.

Current limitations:

- Public Baostock and AKShare data are not execution-grade vendor feeds.
- `can_buy_base` and `can_sell_base` do not include limit-up/limit-down, auction, order-book, liquidity, or order-matching constraints.
- The full 1638-symbol frozen snapshot is pending and will be run on a persistent Linux instance.
