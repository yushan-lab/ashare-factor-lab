"""AKShare cross-source validation with Sina fallback for small samples."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def cross_validate_panel_with_akshare(
    panel: pd.DataFrame,
    output_dir: Path,
    seed: int = 42,
    sleep_seconds: float = 2.0,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = panel.copy()
    if data.empty:
        return _write_result(output, _summary("inconclusive_network", "empty_panel"), pd.DataFrame(), [])
    try:
        import akshare as ak  # noqa: PLC0415
    except Exception as exc:
        return _write_result(output, _summary("inconclusive_network", str(exc)), pd.DataFrame(), [])

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["symbol"] = data["symbol"].astype(str).str.zfill(6)
    symbols = sorted(data["symbol"].dropna().unique().tolist())
    rng = np.random.default_rng(seed)
    chosen = list(rng.choice(symbols, size=min(5, len(symbols)), replace=False))
    records: list[pd.DataFrame] = []
    endpoint_errors: list[dict[str, Any]] = []
    for index, symbol in enumerate(chosen):
        if index:
            time.sleep(sleep_seconds)
        local = data.loc[data["symbol"].eq(symbol)].sort_values("date").head(10).copy()
        if local.empty:
            continue
        remote, endpoint, error = _fetch_symbol(ak, symbol, local["date"].min(), local["date"].max())
        if remote.empty:
            endpoint_errors.append({"symbol": symbol, "error": error or "empty_result", "endpoint": endpoint})
            continue
        mapped = _map_akshare_frame(remote, symbol, endpoint)
        comparison = local.merge(mapped, on=["date", "symbol"], how="inner")
        if comparison.empty:
            endpoint_errors.append({"symbol": symbol, "error": "no_common_dates", "endpoint": endpoint})
            continue
        comparison["endpoint"] = endpoint
        comparison["close_abs_diff"] = (comparison["close"] - comparison["ak_close"]).abs()
        comparison["volume_abs_diff"] = (comparison["volume"] - comparison["ak_volume"]).abs()
        comparison["volume_relative_diff"] = comparison["volume_abs_diff"] / comparison["ak_volume"].replace(0, np.nan)
        comparison["amount_abs_diff"] = (comparison["amount"] - comparison["ak_amount"]).abs()
        comparison["amount_relative_error"] = (
            (comparison["amount"] - comparison["ak_amount"]).abs() / comparison["ak_amount"].replace(0, np.nan)
        )
        comparison["close_match"] = comparison["close_abs_diff"] <= 0.01
        comparison["volume_match"] = comparison["volume"].round().eq(comparison["ak_volume"].round())
        records.append(
            comparison.loc[
                :,
                [
                    "date",
                    "symbol",
                    "endpoint",
                    "close",
                    "ak_close",
                    "volume",
                    "ak_volume",
                    "amount",
                    "ak_amount",
                    "close_match",
                    "volume_match",
                    "close_abs_diff",
                    "volume_abs_diff",
                    "volume_relative_diff",
                    "amount_abs_diff",
                    "amount_relative_error",
                ],
            ]
        )
    frame = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    if frame.empty:
        return _write_result(output, _summary("inconclusive_network", "no_common_records", endpoint_errors), frame, endpoint_errors)
    summary = summarize_cross_source_comparison(frame, endpoint_errors)
    return _write_result(output, summary, frame, endpoint_errors)


def summarize_cross_source_comparison(
    frame: pd.DataFrame,
    endpoint_errors: list[dict[str, Any]],
) -> dict[str, Any]:
    if frame.empty:
        return _summary("inconclusive_network", "no_common_records", endpoint_errors)
    data = frame.copy()
    data["close_abs_diff"] = (data["close"] - data["ak_close"]).abs()
    data["volume_abs_diff"] = (data["volume"] - data["ak_volume"]).abs()
    data["volume_relative_diff"] = data["volume_abs_diff"] / data["ak_volume"].replace(0, np.nan)
    data["amount_abs_diff"] = (data["amount"] - data["ak_amount"]).abs()
    data["amount_relative_error"] = data["amount_abs_diff"] / data["ak_amount"].replace(0, np.nan)
    data["close_exact_match"] = data["close"].eq(data["ak_close"])
    data["close_tolerance_match"] = data["close_abs_diff"] <= 0.01
    data["volume_exact_match"] = data["volume"].round().eq(data["ak_volume"].round())
    data["volume_tolerance_match"] = (data["volume_abs_diff"] <= 2.0) | (data["volume_relative_diff"] <= 1e-6)
    data["amount_exact_match"] = data["amount"].eq(data["ak_amount"])
    data["amount_tolerance_match"] = (data["amount_relative_error"] <= 1e-6) | (data["amount_abs_diff"] <= 1.0)
    close_tol = float(data["close_tolerance_match"].mean())
    volume_tol = float(data["volume_tolerance_match"].mean())
    amount_tol = float(data["amount_tolerance_match"].mean())
    close_exact = float(data["close_exact_match"].mean())
    volume_exact = float(data["volume_exact_match"].mean())
    amount_exact = float(data["amount_exact_match"].mean())
    if close_exact == 1.0 and volume_exact == 1.0 and amount_exact == 1.0:
        status = "passed"
    elif close_tol == 1.0 and volume_tol >= 0.99 and amount_tol >= 0.99:
        status = "passed_with_minor_source_differences"
    else:
        status = "failed"
    endpoint_counts = {str(key): int(value) for key, value in data["endpoint"].value_counts().items()} if "endpoint" in data.columns else {}
    amount_error = data["amount_relative_error"].replace([np.inf, -np.inf], np.nan).dropna()
    max_volume_relative = data["volume_relative_diff"].replace([np.inf, -np.inf], np.nan).dropna()
    max_amount_relative = data["amount_relative_error"].replace([np.inf, -np.inf], np.nan).dropna()
    mismatch = data.loc[
        ~(data["close_tolerance_match"] & data["volume_tolerance_match"] & data["amount_tolerance_match"])
    ].head(10)
    return {
        "status": status,
        "record_count": int(len(data)),
        "symbol_count": int(data["symbol"].nunique()) if "symbol" in data.columns else 0,
        "close_exact_match_rate": close_exact,
        "close_tolerance_match_rate": close_tol,
        "volume_exact_match_rate": volume_exact,
        "volume_tolerance_match_rate": volume_tol,
        "amount_exact_match_rate": amount_exact,
        "amount_tolerance_match_rate": amount_tol,
        "close_match_rate": close_tol,
        "volume_match_rate": volume_tol,
        "amount_relative_error_median": float(amount_error.median()) if not amount_error.empty else None,
        "max_volume_absolute_difference": float(data["volume_abs_diff"].max()),
        "max_volume_relative_difference": float(max_volume_relative.max()) if not max_volume_relative.empty else None,
        "max_amount_relative_difference": float(max_amount_relative.max()) if not max_amount_relative.empty else None,
        "endpoint_counts": endpoint_counts,
        "endpoint_errors": endpoint_errors,
        "mismatch_examples": json.loads(mismatch.to_json(orient="records", date_format="iso")),
    }


def _fetch_symbol(
    ak: Any,
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.DataFrame, str, str | None]:
    start_text = pd.Timestamp(start).strftime("%Y%m%d")
    end_text = pd.Timestamp(end).strftime("%Y%m%d")
    try:
        frame = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_text,
            end_date=end_text,
            adjust="",
        )
        if frame is not None and not frame.empty:
            return frame, "stock_zh_a_hist", None
        hist_error = "empty_stock_zh_a_hist"
    except Exception as exc:
        hist_error = str(exc)
    try:
        frame = ak.stock_zh_a_daily(symbol=_sina_symbol(symbol), start_date=start_text, end_date=end_text, adjust="")
        if frame is not None and not frame.empty:
            return frame, "stock_zh_a_daily", hist_error
        return pd.DataFrame(), "stock_zh_a_daily", f"{hist_error}; empty_stock_zh_a_daily"
    except TypeError:
        try:
            frame = ak.stock_zh_a_daily(symbol=_sina_symbol(symbol), adjust="")
            if frame is not None and not frame.empty:
                return frame, "stock_zh_a_daily", hist_error
            return pd.DataFrame(), "stock_zh_a_daily", f"{hist_error}; empty_stock_zh_a_daily"
        except Exception as exc:
            return pd.DataFrame(), "stock_zh_a_daily", f"{hist_error}; {exc}"
    except Exception as exc:
        return pd.DataFrame(), "stock_zh_a_daily", f"{hist_error}; {exc}"


def _map_akshare_frame(frame: pd.DataFrame, symbol: str, endpoint: str) -> pd.DataFrame:
    date_col = _column(frame, ["date", "日期"], 0)
    close_col = _column(frame, ["close", "收盘"], 3)
    volume_col = _column(frame, ["volume", "成交量"], 6)
    amount_col = _column(frame, ["amount", "成交额"], 7)
    result = pd.DataFrame(
        {
            "date": pd.to_datetime(frame[date_col], errors="coerce"),
            "symbol": symbol,
            "ak_close": pd.to_numeric(frame[close_col], errors="coerce"),
            "ak_volume": pd.to_numeric(frame[volume_col], errors="coerce"),
            "ak_amount": pd.to_numeric(frame[amount_col], errors="coerce"),
        }
    )
    if endpoint == "stock_zh_a_hist":
        result["ak_volume"] = result["ak_volume"] * 100.0
    return result.dropna(subset=["date"])


def _column(frame: pd.DataFrame, names: list[str], fallback_index: int) -> str:
    normalized = {str(column).strip().replace(" ", "").lower(): column for column in frame.columns}
    for name in names:
        key = name.strip().replace(" ", "").lower()
        if key in normalized:
            return str(normalized[key])
    return str(frame.columns[fallback_index])


def _sina_symbol(symbol: str) -> str:
    symbol = str(symbol).zfill(6)
    prefix = "sh" if symbol.startswith(("5", "6", "9")) else "sz"
    return f"{prefix}{symbol}"


def _summary(status: str, error: str, endpoint_errors: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "status": status,
        "record_count": 0,
        "symbol_count": 0,
        "close_match_rate": 0.0,
        "volume_match_rate": 0.0,
        "close_exact_match_rate": 0.0,
        "close_tolerance_match_rate": 0.0,
        "volume_exact_match_rate": 0.0,
        "volume_tolerance_match_rate": 0.0,
        "amount_exact_match_rate": 0.0,
        "amount_tolerance_match_rate": 0.0,
        "max_volume_absolute_difference": None,
        "max_volume_relative_difference": None,
        "max_amount_relative_difference": None,
        "amount_relative_error_median": None,
        "endpoint_counts": {},
        "endpoint_errors": endpoint_errors or [{"error": error}],
        "mismatch_examples": [],
    }


def _write_result(
    output: Path,
    summary: dict[str, Any],
    frame: pd.DataFrame,
    endpoint_errors: list[dict[str, Any]],
) -> dict[str, Any]:
    frame.to_parquet(output / "validation.parquet", index=False)
    summary = dict(summary)
    summary.setdefault("endpoint_errors", endpoint_errors)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "report.md").write_text(_report(summary), encoding="utf-8")
    return {"summary": summary, "records": frame}


def _report(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Cross-source Validation v2",
            "",
            f"- Status: {summary['status']}",
            f"- Records: {summary['record_count']}",
            f"- Close match rate: {summary['close_match_rate']}",
            f"- Volume match rate: {summary['volume_match_rate']}",
            "",
        ]
    )
