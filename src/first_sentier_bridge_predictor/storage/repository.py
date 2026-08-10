"""Repository for predictions and actuals."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy.orm import Session

from first_sentier_bridge_predictor.config import get_settings
from first_sentier_bridge_predictor.models import FundPrediction
from first_sentier_bridge_predictor.storage.models import (
    ActualRecord,
    PredictionRecord,
    get_engine,
    get_session_maker,
    init_db,
)


class Repository:
    """High-level DB access."""

    def __init__(self, session: Session | None = None, settings=None):
        self.session = session
        if session is None:
            settings = settings or get_settings()
            init_db(settings)
            engine = get_engine(settings)
            self.session = get_session_maker(engine)()

    def save_prediction(self, prediction: FundPrediction) -> str:
        if not prediction.id:
            import uuid

            prediction.id = str(uuid.uuid4())
        record = PredictionRecord(
            id=prediction.id,
            prediction_for_date=prediction.prediction_for_date,
            generated_at=prediction.generated_at,
            data_as_of=prediction.data_as_of,
            primary_rule_score=prediction.primary_rule_score,
            ml_available=prediction.ml_available,
            degraded=prediction.degraded,
            payload_json=prediction.model_dump(mode="json"),
        )
        self.session.add(record)
        self.session.commit()
        return record.id

    def get_prediction(self, prediction_id: str) -> FundPrediction | None:
        record = self.session.query(PredictionRecord).filter_by(id=prediction_id).first()
        if not record:
            return None
        return FundPrediction(**record.payload_json)

    def list_predictions(self, limit: int = 100) -> list[FundPrediction]:
        records = (
            self.session.query(PredictionRecord)
            .order_by(PredictionRecord.generated_at.desc())
            .limit(limit)
            .all()
        )
        return [FundPrediction(**r.payload_json) for r in records]

    def get_latest_prediction(self) -> FundPrediction | None:
        record = (
            self.session.query(PredictionRecord)
            .order_by(PredictionRecord.generated_at.desc())
            .first()
        )
        return FundPrediction(**record.payload_json) if record else None

    def save_actual(
        self,
        prediction_id: str,
        returns: dict[int, float],
    ) -> dict[str, Any]:
        record = ActualRecord(
            prediction_id=prediction_id,
            fund_return_1d_pct=returns.get(1),
            fund_return_2d_pct=returns.get(2),
            fund_return_3d_pct=returns.get(3),
            fund_return_5d_pct=returns.get(5),
            fund_return_10d_pct=returns.get(10),
            fund_return_20d_pct=returns.get(20),
            fund_return_60d_pct=returns.get(60),
        )
        self.session.add(record)
        self.session.commit()
        return {"status": "ok", "prediction_id": prediction_id}

    def get_actuals(self, limit: int = 1000) -> list[dict[str, Any]]:
        records = (
            self.session.query(ActualRecord)
            .order_by(ActualRecord.recorded_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "prediction_id": r.prediction_id,
                "fund_return_1d_pct": r.fund_return_1d_pct,
                "fund_return_2d_pct": r.fund_return_2d_pct,
                "fund_return_3d_pct": r.fund_return_3d_pct,
                "fund_return_5d_pct": r.fund_return_5d_pct,
                "fund_return_10d_pct": r.fund_return_10d_pct,
                "fund_return_20d_pct": r.fund_return_20d_pct,
                "fund_return_60d_pct": r.fund_return_60d_pct,
                "recorded_at": r.recorded_at,
            }
            for r in records
        ]

    def calibration_metrics(self) -> dict[str, Any]:
        """Compute simple hit-rate metrics per horizon."""
        rows = (
            self.session.query(PredictionRecord, ActualRecord)
            .join(ActualRecord, PredictionRecord.id == ActualRecord.prediction_id)
            .all()
        )
        if not rows:
            return {"total": 0, "by_horizon": {}}

        by_horizon: dict[int, dict[str, Any]] = defaultdict(lambda: {"total": 0, "correct": 0, "sum_return": 0.0})
        for p, a in rows:
            payload = p.payload_json or {}
            for hp in payload.get("horizon_predictions", []):
                horizon = hp.get("horizon_days")
                if not horizon:
                    continue
                actual_key = f"fund_return_{horizon}d_pct"
                actual = getattr(a, actual_key, None)
                if actual is None:
                    continue
                by_horizon[horizon]["total"] += 1
                pred_bucket = hp.get("hybrid_bucket")
                if actual > 0 and pred_bucket in ("Major Up", "Mildly Up") or actual < 0 and pred_bucket in ("Major Down", "Mildly Down"):
                    by_horizon[horizon]["correct"] += 1
                by_horizon[horizon]["sum_return"] += actual

        result: dict[str, Any] = {}
        for horizon, counts in by_horizon.items():
            t = counts["total"]
            result[str(horizon)] = {
                "total": t,
                "correct": counts["correct"],
                "hit_rate": round(counts["correct"] / t, 4) if t else 0.0,
                "avg_return": round(counts["sum_return"] / t, 4) if t else 0.0,
            }
        return {"total": len(rows), "by_horizon": result}
