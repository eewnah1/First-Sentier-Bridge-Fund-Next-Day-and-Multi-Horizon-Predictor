"""CLI for training, backtesting and predicting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click
import pandas as pd

from first_sentier_bridge_predictor.config import get_settings
from first_sentier_bridge_predictor.data.fetchers import DataFetcher
from first_sentier_bridge_predictor.logging_config import get_logger, setup_logging
from first_sentier_bridge_predictor.scoring.engine import ScoringEngine
from first_sentier_bridge_predictor.scoring.features import build_features
from first_sentier_bridge_predictor.scoring.ml import MultiHorizonML, build_training_data
from first_sentier_bridge_predictor.storage.repository import Repository

logger = get_logger(__name__)


@click.group()
@click.option("--env", default=None, help="Path to .env file.")
@click.pass_context
def cli(ctx, env):
    """First Sentier Bridge Fund Fund predictor CLI."""
    ctx.ensure_object(dict)
    if env:
        ctx.obj["env"] = env
    settings = get_settings(env_file=env)
    setup_logging(settings)
    ctx.obj["settings"] = settings


@cli.command()
@click.option("--mock", is_flag=True, default=False, help="Use synthetic data instead of live fetch.")
@click.pass_context
def predict(ctx, mock):
    """Run a live prediction and print JSON."""
    from first_sentier_bridge_predictor.models import FeatureVector

    settings = ctx.obj["settings"]
    if mock:
        fv = FeatureVector()
        flags = None
    else:
        raw = DataFetcher(settings).fetch_all()
        fv, flags = build_features(raw)
    pred = ScoringEngine(settings).predict(fv, flags)
    Repository(settings=settings).save_prediction(pred)
    print(pred.model_dump_json(indent=2))


@cli.command()
@click.option("--fund-prices", type=click.Path(exists=True), help="Path to NAV CSV/Excel.")
@click.option("--period", default="5y", help="Historical market data period.")
@click.option("--n-splits", default=4, help="Time-series CV splits.")
@click.pass_context
def train(ctx, fund_prices, period, n_splits):
    """Train per-horizon ML models."""
    settings = ctx.obj["settings"]
    fund_df = None
    if fund_prices:
        path = Path(fund_prices)
        fund_df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
        date_col = [c for c in fund_df.columns if "date" in c.lower()][0]
        price_col = [c for c in fund_df.columns if "price" in c.lower() or "nav" in c.lower()][0]
        fund_df[date_col] = pd.to_datetime(fund_df[date_col])
        fund_df = fund_df.set_index(date_col).sort_index()[[price_col]]

    ml = MultiHorizonML(settings)
    if fund_df is not None:
        df = build_training_data(fund_df=fund_df, settings=settings, period=period)
        ml.train(df=df, n_splits=n_splits)
    else:
        ml.train(fund_df=None, n_splits=n_splits)
    print(json.dumps({"status": "trained", "horizons": list(ml.models.keys())}, indent=2))


@cli.command()
@click.option("--fund-prices", required=True, type=click.Path(exists=True), help="NAV CSV/Excel path.")
@click.option("--output-dir", type=click.Path(), default=None, help="Where to write backtest artifacts.")
@click.pass_context
def backtest(ctx, fund_prices, output_dir):
    """Run the unit-price backtest harness (see notebooks/unit_price_backtest.py)."""
    settings = ctx.obj["settings"]
    from first_sentier_bridge_predictor.backtest.historical_features import HistoricalFeatureBuilder
    from first_sentier_bridge_predictor.scoring.engine import ScoringEngine

    path = Path(fund_prices)
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    date_col = [c for c in df.columns if "date" in c.lower()][0]
    price_col = [c for c in df.columns if "price" in c.lower() or "nav" in c.lower()][0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    nav = df[price_col].astype(float)

    cache_path = settings.data_dir / "market_cache_v2.parquet"
    ml = MultiHorizonML(settings)
    try:
        train_df = build_training_data(fund_df=nav.to_frame(name="nav"), settings=settings, period="5y", cache_path=str(cache_path))
        ml.train(df=train_df, n_splits=4)
    except Exception as exc:
        logger.warning("ML training failed for backtest: %s", exc)
    builder = HistoricalFeatureBuilder(period="5y", cache_path=str(cache_path))
    feature_df = builder.build(dates=nav.index)

    engine = ScoringEngine(settings, ml=ml)
    records = []
    out_dir = Path(output_dir) if output_dir else settings.data_dir / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, date in enumerate(nav.index):
        row = feature_df.loc[date]
        fv = builder.to_feature_vector(row, data_as_of=date.isoformat())
        try:
            pred = engine.predict(fv)
            for hp in pred.horizon_predictions:
                h = hp.horizon_days
                future_idx = i + h
                if future_idx < len(nav):
                    fut_ret = nav.iloc[future_idx] / nav.iloc[i] - 1.0
                    bucket_actual = _classify_return(fut_ret * 100, h)
                    records.append({
                        "date": date,
                        "horizon": h,
                        "primary_score": pred.primary_rule_score,
                        "hybrid_bucket": hp.hybrid_bucket,
                        "actual_return_pct": round(fut_ret * 100, 3),
                        "actual_bucket": bucket_actual,
                        "correct": hp.hybrid_bucket == bucket_actual,
                    })
        except Exception as exc:
            logger.warning("Backtest prediction failed for %s: %s", date, exc)

    backtest_df = pd.DataFrame(records)
    if not backtest_df.empty:
        backtest_df.to_csv(out_dir / "unit_price_backtest.csv", index=False)
        summary = _summarize(backtest_df)
        with open(out_dir / "unit_price_backtest_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(json.dumps(summary, indent=2))
    else:
        print(json.dumps({"error": "No backtest records produced"}, indent=2))


def _classify_return(ret: float, horizon: int) -> str:
    from first_sentier_bridge_predictor.config import get_settings
    settings = get_settings()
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


def _summarize(df: pd.DataFrame) -> dict:
    result: dict[str, Any] = {}
    for h, grp in df.groupby("horizon"):
        total = len(grp)
        if total == 0:
            continue
        bullish = grp[grp["hybrid_bucket"].isin(["Major Up", "Mildly Up"])]
        result[f"horizon_{h}d"] = {
            "total_days": total,
            "correct": int(grp["correct"].sum()),
            "overall_accuracy": round(grp["correct"].mean(), 4),
            "bullish_signals": len(bullish),
            "bullish_hit_rate": round(bullish["correct"].mean(), 4) if len(bullish) else None,
            "bullish_avg_return_pct": round(bullish["actual_return_pct"].mean(), 4) if len(bullish) else None,
        }
    return result


if __name__ == "__main__":
    cli()
