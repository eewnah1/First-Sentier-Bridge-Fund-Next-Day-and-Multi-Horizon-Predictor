"""Backtest the First Sentier Bridge Fund Fund (SGD) predictor against actual NAV history.

Usage:
    python notebooks/unit_price_backtest.py

Inputs:
    notebooks/data/first_sentier_unit_prices.xlsx (or .csv)

Outputs:
    data/backtest/unit_price_backtest.csv
    data/backtest/unit_price_backtest_summary.json
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from first_sentier_bridge_predictor.backtest.historical_features import (
    HistoricalFeatureBuilder,
)
from first_sentier_bridge_predictor.config import get_settings
from first_sentier_bridge_predictor.scoring.engine import ScoringEngine
from first_sentier_bridge_predictor.scoring.ml import MultiHorizonML


def _load_nav(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)

    date_col = [c for c in df.columns if "date" in c.lower()][0]
    price_col = [c for c in df.columns if "price" in c.lower() or "nav" in c.lower()][0]
    df[date_col] = pd.to_datetime(df[date_col], format="%d %b %Y", errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    df = df.dropna(subset=[price_col])
    return df[[price_col]]


def _classify_return(ret: float, horizon: int, settings) -> str:
    th = settings.bucket_return_thresholds.get(horizon, [2.0, 0.7, -0.7, -2.0])
    major_up, mildly_up, mildly_down, major_down = th
    if ret >= major_up:
        return "Major Up"
    if ret >= mildly_up:
        return "Mildly Up"
    if ret <= major_down:
        return "Major Down"
    if ret <= mildly_down:
        return "Mildly Down"
    if ret < 0:
        return "Mildly Down"
    return "Mildly Up"


def _safe_float(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(float(v), 6)


def main() -> int:
    settings = get_settings()
    nav_path = Path("notebooks/data/first_sentier_unit_prices.xlsx")
    if not nav_path.exists():
        nav_path = Path("notebooks/data/first_sentier_unit_prices.csv")
    if not nav_path.exists():
        raise FileNotFoundError("No NAV file found in notebooks/data/")

    df = _load_nav(nav_path)
    nav = df.iloc[:, 0].astype(float)
    print(f"Loaded {len(nav)} NAV rows from {nav_path.name}; date range {nav.index.min().date()} to {nav.index.max().date()}")

    out_dir = settings.data_dir / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)

    ml = MultiHorizonML(settings)
    try:
        print("Training per-horizon ML and quantile models (this may take a moment)...")
        cache_path = settings.data_dir / "market_cache_v2.parquet"
        from first_sentier_bridge_predictor.scoring.ml import build_training_data

        train_df = build_training_data(
            fund_df=nav.to_frame(name="nav"),
            settings=settings,
            period="5y",
            cache_path=str(cache_path),
        )
        ml.train(df=train_df, n_splits=4)
    except Exception as exc:
        print(f"ML training skipped/failed: {exc}")

    cache_path = settings.data_dir / "market_cache_v2.parquet"
    builder = HistoricalFeatureBuilder(period="5y", cache_path=str(cache_path))
    feature_df = builder.build(dates=nav.index)

    # Add lagged fund returns to the feature DataFrame so the ML model sees the same
    # inputs at inference time as it saw during training.
    fund_returns = pd.DataFrame(index=nav.index)
    for h in settings.horizons:
        fund_returns[f"fund_{h}d_return_pct"] = nav.pct_change(periods=h, fill_method=None) * 100.0
    feature_df = feature_df.join(fund_returns, how="left")

    engine = ScoringEngine(settings, ml=ml)
    records = []

    for i, date in enumerate(nav.index):
        row = feature_df.loc[date]
        fv = builder.to_feature_vector(row, data_as_of=date.isoformat())
        try:
            pred = engine.predict(fv)
            for hp in pred.horizon_predictions:
                h = hp.horizon_days
                future_idx = i + h
                if future_idx >= len(nav):
                    continue
                fut_ret = (nav.iloc[future_idx] / nav.iloc[i] - 1.0) * 100.0
                actual_bucket = _classify_return(fut_ret, h, settings)
                lower = hp.confidence_interval_lower_pct
                upper = hp.confidence_interval_upper_pct
                ci_hit = False
                if lower is not None and upper is not None:
                    lo, up = sorted([lower, upper])
                    ci_hit = lo <= fut_ret <= up
                record = {
                    "date": date,
                    "horizon": h,
                    "primary_score": pred.primary_rule_score,
                    "primary_bucket": hp.primary_bucket,
                    "hybrid_bucket": hp.hybrid_bucket,
                    "ml_bucket": hp.ml_bucket,
                    "confidence": hp.confidence,
                    "overall_confidence": hp.overall_confidence,
                    "expected_return_pct": hp.expected_return_pct,
                    "quantile_10_pct": hp.quantile_10_pct,
                    "quantile_50_pct": hp.quantile_50_pct,
                    "quantile_90_pct": hp.quantile_90_pct,
                    "ci_lower_pct": lower,
                    "ci_upper_pct": upper,
                    "ci_hit": ci_hit,
                    "actual_return_pct": round(fut_ret, 3),
                    "actual_bucket": actual_bucket,
                    "correct": hp.hybrid_bucket == actual_bucket,
                }
                records.append(record)
        except Exception as exc:
            print(f"Prediction failed for {date.date()}: {exc}")

    backtest_df = pd.DataFrame(records)
    summary: dict[str, Any] = {"generated_at": datetime.utcnow().isoformat(), "nav_file": str(nav_path)}

    if not backtest_df.empty:
        backtest_df.to_csv(out_dir / "unit_price_backtest.csv", index=False)
        summary["total_evaluated"] = len(backtest_df)
        summary["nav_dates"] = len(nav)

        by_horizon = {}
        for h, grp in backtest_df.groupby("horizon"):
            total = len(grp)
            bullish = grp[grp["hybrid_bucket"].isin(["Major Up", "Mildly Up"])]
            bearish = grp[grp["hybrid_bucket"].isin(["Major Down", "Mildly Down"])]

            ci_rows = grp.dropna(subset=["ci_lower_pct", "ci_upper_pct"])
            ci_coverage = None
            if not ci_rows.empty:
                ci_coverage = round(float(ci_rows["ci_hit"].mean()), 4)

            by_horizon[f"horizon_{h}d"] = {
                "total": total,
                "overall_accuracy": round(float(grp["correct"].mean()), 4),
                "bullish_signals": int(len(bullish)),
                "bullish_hit_rate": round(float(bullish["correct"].mean()), 4) if len(bullish) else None,
                "bullish_avg_return_pct": round(float(bullish["actual_return_pct"].mean()), 4) if len(bullish) else None,
                "bearish_signals": int(len(bearish)),
                "bearish_hit_rate": round(float(bearish["correct"].mean()), 4) if len(bearish) else None,
                "bearish_avg_return_pct": round(float(bearish["actual_return_pct"].mean()), 4) if len(bearish) else None,
                "buy_and_hold_avg_return_pct": round(float(grp["actual_return_pct"].mean()), 4),
                "ci_coverage_80": ci_coverage,
                "avg_ci_width_pct": round(float((ci_rows["ci_upper_pct"] - ci_rows["ci_lower_pct"]).abs().mean()), 4) if not ci_rows.empty else None,
            }
        summary["by_horizon"] = by_horizon

        top_features = {}
        for h in settings.horizons:
            imps = ml.feature_importances(horizon=h)
            sorted_imps = sorted(imps, key=lambda x: x.get("importance", 0.0), reverse=True)[:8]
            top_features[f"horizon_{h}d"] = sorted_imps
        summary["top_features_per_horizon"] = top_features

        latest_nav = float(nav.iloc[-1])
        earliest_nav = float(nav.iloc[0])
        nav_12m_return_pct = round((latest_nav / earliest_nav - 1.0) * 100, 4)
        summary["holding_context"] = {
            "current_nav": _safe_float(latest_nav),
            "nav_12m_return_pct": _safe_float(nav_12m_return_pct),
        }
    else:
        summary["error"] = "No backtest records produced"

    with open(out_dir / "unit_price_backtest_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
