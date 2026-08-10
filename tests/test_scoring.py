"""Scoring engine tests."""

from __future__ import annotations

import pandas as pd

from first_sentier_bridge_predictor.data.fetchers import FetchResult
from first_sentier_bridge_predictor.models import Direction, HorizonPrediction
from first_sentier_bridge_predictor.scoring.engine import ScoringEngine
from first_sentier_bridge_predictor.scoring.features import build_features


def _mock_raw() -> dict[str, FetchResult]:
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=40)
    base = 100.0
    data = {}
    for t in ["AAXJ", "EWT", "^TWII", "EPHE", "EWH", "EWS", "^STI", "SMH", "^KS11", "EWY", "A35.SI", "^TNX", "DX-Y.NYB", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "SGD=X", "AUDSGD=X", "^TNX", "TIP", "CNH=X", "^HSI", "^KS11", "KRW=X", "TWD=X", "HG=F"]:
        s = pd.Series([base * (1.0 + 0.002 * i) for i in range(len(dates))], index=dates)
        data[t] = s

    multi = pd.DataFrame(data)

    def _result(name: str, df: pd.DataFrame) -> FetchResult:
        return FetchResult(name=name, data={"df": df}, status="ok", last_success_at="now", ticker=name)

    return {
        "us_tech": _result("us_tech", multi[["AAXJ", "EWT", "^TWII", "EPHE"]]),
        "spx": _result("spx", multi[["^STI", "EWS"]]),
        "nvidia_semis": _result("nvidia_semis", multi[["EWT", "^TWII", "SMH", "EPHE", "EWH", "EWS"]]),
        "tsm_taiwan": _result("tsm_taiwan", multi[["EWT", "^TWII"]]),
        "sk_hynix_korea": _result("sk_hynix_korea", multi[["EWY", "^KS11"]]),
        "samsung_korea": _result("samsung_korea", multi[["EWS", "^STI", "EWH"]]),
        "japan_tech": _result("japan_tech", multi[["A35.SI", "^TNX"]]),
        "nikkei": _result("nikkei", multi[["^STI", "EWS"]]),
        "dxy": _result("dxy", multi[["DX-Y.NYB"]]),
        "vix_global_risk": _result("vix_global_risk", multi[["^VIX", "^VIX3M", "^VIX9D", "^VVIX"]]),
        "aud_usd": _result("aud_usd", multi[["SGD=X", "AUDSGD=X"]]),
        "us_10y": _result("us_10y", multi[["^TNX"]]),
        "real_yields": _result("real_yields", multi[["TIP"]]),
        "china_asia": _result("china_asia", multi[["^HSI", "CNH=X"]]),
        "kospi": _result("kospi", multi[["^KS11"]]),
        "foreign_flow": _result("foreign_flow", multi[["KRW=X", "TWD=X", "SGD=X"]]),
        "copper": _result("copper", multi[["HG=F"]]),
    }


def test_engine_returns_all_horizons(settings):
    fv, flags = build_features(_mock_raw())
    engine = ScoringEngine(settings)
    pred = engine.predict(fv, flags)
    assert pred.primary_rule_score > 0
    assert len(pred.horizon_predictions) == len(settings.horizons)
    assert all(isinstance(hp, HorizonPrediction) for hp in pred.horizon_predictions)


def test_bearish_case_returns_bearish_bucket(settings):
    raw = _mock_raw()
    # Force the last day to have large negative returns by rewriting close data.
    for key in ["us_tech", "nvidia_semis", "tsm_taiwan", "sk_hynix_korea", "samsung_korea", "japan_tech"]:
        df = raw[key].data["df"]
        for col in df.columns:
            df.loc[df.index[-1], col] = df.loc[df.index[-2], col] * 0.96
    fv, flags = build_features(raw)
    pred = ScoringEngine(settings).predict(fv, flags)
    first = pred.horizon_predictions[0]
    assert Direction(first.hybrid_bucket) in (Direction.MILDLY_DOWN, Direction.MAJOR_DOWN)
