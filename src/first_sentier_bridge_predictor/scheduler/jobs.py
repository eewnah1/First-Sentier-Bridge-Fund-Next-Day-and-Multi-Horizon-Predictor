"""APScheduler background job to refresh the prediction every 15 minutes."""

from __future__ import annotations

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from first_sentier_bridge_predictor.config import Settings
from first_sentier_bridge_predictor.data.fetchers import DataFetcher
from first_sentier_bridge_predictor.logging_config import get_logger
from first_sentier_bridge_predictor.scoring.engine import ScoringEngine
from first_sentier_bridge_predictor.scoring.features import build_features
from first_sentier_bridge_predictor.storage.repository import Repository

logger = get_logger(__name__)


_scheduler: BackgroundScheduler | None = None


def _refresh_prediction() -> None:
    try:
        from first_sentier_bridge_predictor.config import get_settings

        settings = get_settings()
        raw = DataFetcher(settings).fetch_all()
        features, flags = build_features(raw)
        prediction = ScoringEngine(settings).predict(features, flags)
        Repository(settings).save_prediction(prediction)
        logger.info("Scheduled prediction refreshed (score=%s)", prediction.primary_rule_score)
    except Exception:  # noqa: BLE001
        logger.exception("Scheduled refresh failed")


def start_scheduler(settings: Settings) -> BackgroundScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = BackgroundScheduler()
        _scheduler.add_job(
            _refresh_prediction,
            IntervalTrigger(minutes=settings.refresh_interval_minutes),
            id="refresh_prediction",
            replace_existing=True,
        )
        _scheduler.start()
    return _scheduler


def stop_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown()
        _scheduler = None
