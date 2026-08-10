"""Feature engineering tests."""

from __future__ import annotations

import pandas as pd

from first_sentier_bridge_predictor.data.fetchers import FetchResult
from first_sentier_bridge_predictor.models import FeatureVector
from first_sentier_bridge_predictor.scoring.features import build_features


def _mock_raw() -> dict[str, FetchResult]:
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=30)
    base = 100.0
    data = {}
    for t in ["AAXJ", "EWT", "^TWII", "EPHE", "EWH", "EWS", "^STI", "SMH", "^KS11", "EWY", "A35.SI", "^TNX", "DX-Y.NYB", "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "SGD=X", "AUDSGD=X", "^TNX", "TIP", "CNH=X", "^HSI", "^KS11", "KRW=X", "TWD=X", "HG=F"]:
        s = pd.Series([base * (1.0 + 0.001 * i) for i in range(len(dates))], index=dates)
        data[t] = s

    def _result(ticker: str, df: pd.DataFrame) -> FetchResult:
        return FetchResult(name=ticker, data={"df": df}, status="ok", last_success_at="now", ticker=ticker)

    # Construct a multi-ticker close dataframe
    multi = pd.DataFrame(data)
    return {
        "us_tech": _result("AAXJ", multi[["AAXJ", "EWT", "^TWII", "EPHE"]]),
        "spx": _result("^STI", multi[["^STI", "EWS"]]),
        "nvidia_semis": _result("EWT", multi[["EWT", "^TWII", "SMH", "EPHE", "EWH", "EWS"]]),
        "tsm_taiwan": _result("EWT", multi[["EWT", "^TWII"]]),
        "sk_hynix_korea": _result("EWY", multi[["EWY", "^KS11"]]),
        "samsung_korea": _result("EWS", multi[["EWS", "^STI", "EWH"]]),
        "japan_tech": _result("A35.SI", multi[["A35.SI", "^TNX"]]),
        "nikkei": _result("^STI", multi[["^STI", "EWS"]]),
        "dxy": _result("DX-Y.NYB", multi[["DX-Y.NYB"]]),
        "vix_global_risk": _result("^VIX", multi[["^VIX", "^VIX3M", "^VIX9D", "^VVIX"]]),
        "aud_usd": _result("SGD=X", multi[["SGD=X", "AUDSGD=X"]]),
        "us_10y": _result("^TNX", multi[["^TNX"]]),
        "real_yields": _result("TIP", multi[["TIP"]]),
        "china_asia": _result("^HSI", multi[["^HSI", "CNH=X"]]),
        "kospi": _result("^KS11", multi[["^KS11"]]),
        "foreign_flow": _result("KRW=X", multi[["KRW=X", "TWD=X", "SGD=X"]]),
        "copper": _result("HG=F", multi[["HG=F"]]),
    }


def test_build_features_populates_key_fields():
    fv, flags = build_features(_mock_raw())
    assert isinstance(fv, FeatureVector)
    assert fv.us_tech_change_pct is not None
    assert fv.nvda_change_pct is not None
    assert fv.tsm_change_pct is not None
    assert flags.degraded is False


def test_build_features_degraded_on_missing_source():
    raw = _mock_raw()
    raw["dxy"] = FetchResult(name="dxy", status="failed", error="network error")
    fv, flags = build_features(raw)
    assert flags.degraded is True
