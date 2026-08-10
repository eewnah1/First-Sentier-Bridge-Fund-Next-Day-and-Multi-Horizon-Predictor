"""API routes for predictions, status, calibration and history."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from first_sentier_bridge_predictor.config import get_settings
from first_sentier_bridge_predictor.data.fetchers import DataFetcher
from first_sentier_bridge_predictor.logging_config import get_logger
from first_sentier_bridge_predictor.models import HoldingContext
from first_sentier_bridge_predictor.scoring.engine import ScoringEngine
from first_sentier_bridge_predictor.scoring.features import build_features
from first_sentier_bridge_predictor.scoring.ml import MultiHorizonML
from first_sentier_bridge_predictor.storage.repository import Repository
from first_sentier_bridge_predictor.timezone import now_sgt

logger = get_logger(__name__)
router = APIRouter()


class PredictRequest(BaseModel):
    notes: str = ""


class ActualRequest(BaseModel):
    fund_return_1d_pct: float | None = None
    fund_return_2d_pct: float | None = None
    fund_return_3d_pct: float | None = None
    fund_return_5d_pct: float | None = None
    fund_return_10d_pct: float | None = None
    fund_return_20d_pct: float | None = None
    fund_return_60d_pct: float | None = None


def _repo() -> Repository:
    return Repository()


def _engine() -> ScoringEngine:
    return ScoringEngine(get_settings())


def _fetcher() -> DataFetcher:
    return DataFetcher(get_settings())


def _fallback_raw() -> dict[str, Any]:
    return {}


def _holding_context() -> HoldingContext | None:
    """Return the user's holding context, merging backtest summary and env settings."""
    settings = get_settings()
    hc: dict[str, Any] = {}
    summary_path = settings.data_dir / "backtest" / "unit_price_backtest_summary.json"
    if summary_path.exists():
        try:
            import json

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            hc = dict(summary.get("holding_context") or {})
            hc["current_nav"] = summary.get("latest_nav", hc.get("current_nav"))
        except Exception:  # noqa: BLE001
            logger.exception("Failed to parse backtest summary")

    cost = hc.get("holding_cost") if hc.get("holding_cost") is not None else settings.holding_cost
    value = hc.get("holding_value") if hc.get("holding_value") is not None else settings.holding_value
    units = hc.get("holding_units") if hc.get("holding_units") is not None else settings.holding_units
    if cost is None or value is None or units is None:
        return None

    current_nav = hc.get("current_nav") if hc.get("current_nav") is not None else value / units if units else None
    avg_cost = cost / units if units else None
    breakeven = avg_cost
    distance = round((breakeven / current_nav - 1.0) * 100, 4) if current_nav and breakeven else None
    unrealised = round((value / cost - 1.0) * 100, 4) if cost else None
    return HoldingContext(
        current_nav=round(current_nav, 4) if current_nav else None,
        holding_cost=round(cost, 2),
        holding_value=round(value, 2),
        holding_units=round(units, 4),
        avg_cost_per_unit=round(avg_cost, 4) if avg_cost else None,
        breakeven_nav=round(breakeven, 4) if breakeven else None,
        distance_to_breakeven_pct=distance,
        unrealised_pl_pct=unrealised,
    )


@router.get("/status")
async def status() -> dict[str, Any]:
    return {
        "now_sgt": now_sgt().isoformat(),
        "env": get_settings().app_env,
        "database_url": get_settings().database_url,
        "ml_available": MultiHorizonML(get_settings()).is_available(),
    }


@router.post("/predict", response_model=dict[str, Any])
async def predict_manual(body: PredictRequest | None = None) -> dict[str, Any]:
    """Trigger a fresh prediction from live data and store it."""
    body = body or PredictRequest()
    fetcher = _fetcher()
    raw: dict[str, Any] | None = None
    fetch_errors: list[str] = []
    try:
        raw = fetcher.fetch_all()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Live fetch failed; using fallback")
        fetch_errors.append(f"Live fetch failed: {exc}")
        raw = _fallback_raw()

    try:
        features, flags = build_features(raw)
        if fetch_errors:
            flags.degraded = True
        prediction = _engine().predict(features, flags)
        prediction.holding_context = _holding_context()
        if body.notes:
            prediction.errors.append(body.notes)
        if fetch_errors:
            prediction.errors.extend(fetch_errors)
            prediction.degraded = True
        _repo().save_prediction(prediction)
        return prediction.model_dump()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction endpoint failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/predict/latest", response_model=dict[str, Any] | None)
async def latest_prediction() -> dict[str, Any] | None:
    """Return the most recent stored prediction."""
    try:
        pred = _repo().get_latest_prediction()
        return pred.model_dump() if pred else None
    except Exception as exc:  # noqa: BLE001
        logger.exception("Latest prediction lookup failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/predict/{prediction_id}", response_model=dict[str, Any])
async def get_prediction(prediction_id: str) -> dict[str, Any]:
    pred = _repo().get_prediction(prediction_id)
    if not pred:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return pred.model_dump()


@router.post("/actuals/{prediction_id}")
async def record_actual(
    prediction_id: str,
    body: ActualRequest,
) -> dict[str, Any]:
    """Store the realised returns for a past prediction (used for calibration)."""
    try:
        repo = _repo()
        returns = {
            1: body.fund_return_1d_pct,
            2: body.fund_return_2d_pct,
            3: body.fund_return_3d_pct,
            5: body.fund_return_5d_pct,
            10: body.fund_return_10d_pct,
            20: body.fund_return_20d_pct,
            60: body.fund_return_60d_pct,
        }
        repo.save_actual(prediction_id, returns)
        return {"status": "ok", "prediction_id": prediction_id}
    except Exception as exc:  # noqa: BLE001
        logger.exception("Record actual failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/calibration")
async def calibration() -> dict[str, Any]:
    """Return simple per-horizon hit-rate metrics."""
    try:
        metrics = _repo().calibration_metrics()
        return metrics
    except Exception as exc:  # noqa: BLE001
        logger.exception("Calibration metrics failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/ml/importance")
async def ml_importance(horizon: int | None = Query(default=None)) -> list[dict[str, Any]]:
    """Return ML feature importances for a horizon."""
    try:
        return MultiHorizonML(get_settings()).feature_importances(horizon=horizon)
    except Exception as exc:  # noqa: BLE001
        logger.exception("ML importance failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/holding")
async def holding() -> dict[str, Any]:
    """Return the user's current holding / breakeven context."""
    hc = _holding_context()
    if hc is None:
        return {"available": False, "message": "No holding context configured"}
    return {"available": True, "holding_context": hc.model_dump()}


@router.get("/backtest/summary")
async def backtest_summary() -> dict[str, Any]:
    """Return the last unit-price backtest summary (if available)."""
    summary_path = get_settings().data_dir / "backtest" / "unit_price_backtest_summary.json"
    if not summary_path.exists():
        return {"available": False, "message": "No backtest summary found"}
    try:
        import json

        return {"available": True, **json.loads(summary_path.read_text(encoding="utf-8"))}
    except Exception as exc:  # noqa: BLE001
        logger.exception("Backtest summary read failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
