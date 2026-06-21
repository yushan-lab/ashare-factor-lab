# AutoDL Runbook

Use a persistent Linux instance when local Windows networking blocks Baostock sockets or AKShare/Eastmoney stock-history endpoints.

```bash
git clone <your-repo-url> ashare-factor-lab
cd ashare-factor-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev,real-data,baostock]"
pytest -q
python -m ashare_factor_lab.cli probe-cni-universe --index-code 399311 --cutoff-date 20251231 --output artifacts/provider_probe/cni
python -m ashare_factor_lab.cli probe-real-sources --start-date 20240101 --end-date 20251231 --output artifacts/provider_probe
python -m ashare_factor_lab.cli download-baostock-mini-pilot --start-date 20240101 --end-date 20251231 --max-symbols 20 --output data/raw/baostock/mini_pilot
python -m ashare_factor_lab.cli explain-nonmember-rows --market-panel data/processed/baostock_mini_pilot/market_panel.parquet --universe data/processed/baostock_mini_pilot/universe_daily.parquet --output artifacts/nonmember_analysis
python -m ashare_factor_lab.cli audit-real --input data/processed/baostock_mini_pilot/market_panel.parquet --universe data/processed/baostock_mini_pilot/universe_daily.parquet --output artifacts/real_data_mini_pilot
python -m ashare_factor_lab.cli build-historical-universe --start-date 20140101 --end-date 20251231 --output data/raw/baostock/historical_universe
python -m ashare_factor_lab.cli download-baostock-medium-pilot --start-date 20140101 --end-date 20251231 --max-symbols 100 --output data/raw/baostock/medium_pilot
python -m ashare_factor_lab.cli audit-real --input data/processed/baostock_medium_pilot/market_panel.parquet --universe data/processed/baostock_medium_pilot/universe_daily.parquet --eligibility data/processed/baostock_medium_pilot/eligibility_daily.parquet --output artifacts/real_data_medium_pilot
```

Do not use synthetic fallback. Do not use cutoff-after universe snapshots.
