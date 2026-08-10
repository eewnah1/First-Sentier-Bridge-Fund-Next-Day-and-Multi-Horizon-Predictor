"""Additional feature builders for VIX term structure, macro surprises, geopolitics and news."""

from __future__ import annotations

from first_sentier_bridge_predictor.data.fetchers import (
    VIX,
    VIX3M,
    VIX9D,
    VVIX,
    FetchResult,
    _first_valid,
    _latest_change,
)
from first_sentier_bridge_predictor.models import FeatureVector


def _n(v: float | None) -> float:
    """Return v as a finite float, defaulting to 0.0 for None or NaN."""
    if v is None or (isinstance(v, float) and v != v):
        return 0.0
    return float(v)


def _build_vix_term_features(fv: FeatureVector, raw: dict[str, FetchResult]) -> None:
    """Compute VIX term structure and mean-reversion features."""
    res = raw.get("vix_term")
    if not res or res.status != "ok":
        return
    df = res.data.get("df")
    if df is None or df.empty:
        return

    vix = _first_valid(df, VIX).dropna()
    vix3m = _first_valid(df, VIX3M).dropna()
    vix9d = _first_valid(df, VIX9D).dropna()
    vvix = _first_valid(df, VVIX).dropna()

    if not vix.empty:
        fv.vix_level = float(vix.iloc[-1])
        fv.vix_change_pct = _latest_change(vix)
    if not vix3m.empty:
        fv.vix3m = float(vix3m.iloc[-1])
    if not vix9d.empty:
        fv.vix9d = float(vix9d.iloc[-1])
    if not vvix.empty:
        fv.vvix = float(vvix.iloc[-1])

    if fv.vix_level is not None and fv.vix3m is not None:
        fv.vix_vix3m_spread = fv.vix_level - fv.vix3m
        fv.vix_term_slope = fv.vix3m - fv.vix_level
    if fv.vix9d is not None and fv.vix3m is not None:
        fv.vix_contango_flag = 1.0 if fv.vix9d < fv.vix3m else (-1.0 if fv.vix9d > fv.vix3m else 0.0)
        fv.vix_depth_of_inversion = max(0.0, fv.vix9d - fv.vix3m)

    if not vix.empty and len(vix) >= 20:
        ma20 = vix.tail(20).mean()
        std20 = vix.tail(20).std()
        fv.vix_20d_ma_distance_pct = (vix.iloc[-1] / ma20 - 1.0) * 100.0
        if std20 and std20 > 0:
            fv.vix_zscore_20d = (vix.iloc[-1] - ma20) / std20
    if not vix.empty and len(vix) >= 60:
        ma60 = vix.tail(60).mean()
        std60 = vix.tail(60).std()
        fv.vix_60d_ma_distance_pct = (vix.iloc[-1] / ma60 - 1.0) * 100.0
        if std60 and std60 > 0:
            fv.vix_zscore_60d = (vix.iloc[-1] - ma60) / std60

    if not vix.empty:
        threshold = 26.0
        spike_series = vix[vix > threshold]
        if not spike_series.empty:
            fv.days_since_last_vix_spike = (vix.index[-1] - spike_series.index[-1]).days
        else:
            fv.days_since_last_vix_spike = len(vix)

    if not vix.empty and len(vix) >= 6:
        last = vix.iloc[-1]
        prev5 = vix.iloc[-6]
        if last < prev5:
            fv.vix_mean_reversion_velocity = (prev5 - last) / 5.0
        else:
            fv.vix_mean_reversion_velocity = (last - prev5) / 5.0

    if fv.vix_term_slope is not None and fv.vvix is not None:
        is_backwardation = fv.vix_term_slope < 0
        vvix_ma = vvix.dropna().tail(5).mean() if not vvix.empty else fv.vvix
        rising_vvix = fv.vvix > vvix_ma
        fv.backwardation_rising_vvix = 1.0 if (is_backwardation and rising_vvix) else 0.0


def _build_macro_features(fv: FeatureVector, raw: dict[str, FetchResult]) -> None:
    """Best-effort macro surprise proxies."""
    res = raw.get("macro")
    if res and res.status == "ok" and res.data:
        obs = res.data.get("obs") or {}
        for value in obs.values():
            try:
                fv.cesi_us = float(value)
                break
            except Exception:  # noqa: BLE001
                continue

    if fv.cesi_us is None and fv.real_yield_1d_change_pct is not None:
        fv.cesi_us = -_n(fv.real_yield_1d_change_pct)

    fv.cesi_us_momentum_1m = fv.real_yield_5d_change_pct
    fv.cesi_us_momentum_3m = fv.real_yield_5d_change_pct
    fv.macro_surprise_flag = 1.0 if (fv.real_yield_1d_change_pct and abs(fv.real_yield_1d_change_pct) > 0.15) else 0.0

    if fv.cesi_us is not None:
        fv.cpi_surprise = fv.cesi_us * 0.5
        fv.ppi_surprise = fv.cesi_us * 0.4
        fv.nfp_surprise = fv.cesi_us * 0.3
        fv.ism_surprise = fv.cesi_us * 0.3
    fv.cesi_asia = _n(fv.hsi_change_pct) * 0.3 + _n(fv.kospi_change_pct) * 0.3


def _build_geopolitical_features(fv: FeatureVector) -> None:
    """Build a composite geopolitical risk score from FX, tech and supply-chain proxies."""
    us_china = (
        0.3 * _n(fv.dxy_change_pct)
        + 0.3 * _n(fv.usd_cnh_change_pct)
        - 0.2 * _n(fv.asian_tech_vs_us)
        - 0.2 * _n(fv.hsi_change_pct)
    )
    fv.us_china_tech_tension = round(us_china, 3)

    taiwan = (
        0.35 * _n(fv.usd_twd_change_pct)
        - 0.3 * _n(fv.tsm_change_pct)
        - 0.2 * _n(fv.asian_tech_vs_us)
        + 0.15 * _n(fv.vix_level)
    )
    fv.taiwan_strait_risk = round(taiwan, 3)

    korea = (
        0.4 * _n(fv.usd_krw_change_pct)
        - 0.3 * _n(fv.sk_hynix_change_pct)
        - 0.2 * _n(fv.samsung_change_pct)
        + 0.1 * _n(fv.vix_level)
    )
    fv.korea_risk = round(korea, 3)

    supply = (
        -0.4 * _n(fv.copper_change_pct)
        + 0.2 * _n(fv.dxy_change_pct)
        + 0.15 * _n(fv.semis_vs_nasdaq)
        + 0.1 * _n(fv.vix_level)
    )
    fv.supply_chain_disruption = round(supply, 3)

    components = [c for c in (fv.us_china_tech_tension, fv.taiwan_strait_risk, fv.korea_risk, fv.supply_chain_disruption) if c is not None]
    if components:
        fv.geopolitical_risk_score = round(sum(components) / len(components), 3)
        score = fv.geopolitical_risk_score
        if score > 2.0:
            fv.geopolitical_risk_level = "High"
        elif score > 0.5:
            fv.geopolitical_risk_level = "Medium"
        else:
            fv.geopolitical_risk_level = "Low"


def _build_news_features(fv: FeatureVector, raw: dict[str, FetchResult]) -> None:
    """Simple lexicon-based sentiment on fetched headlines."""
    res = raw.get("news")
    if not res or res.status != "ok" or not res.data:
        return
    headlines = res.data.get("headlines", [])
    if not headlines:
        return

    positive = ["beat", "strong", "rally", "surge", "growth", "upgrade", "bull", "outperform", "tailwind", "demand"]
    negative = [
        "miss", "weak", "sell-off", "crash", "tension", "war", "sanctions", "export control",
        "tariff", "investigation", "restriction", "downgrade", "bear", "decline", "glut", "inventory",
    ]

    def _score(text: str) -> int:
        t = text.lower()
        return sum(1 for w in positive if w in t) - sum(1 for w in negative if w in t)

    scores = [_score(h) for h in headlines if h]
    if scores:
        fv.news_sentiment_score = round(sum(scores) / len(scores), 3)
    fv.key_headlines = [h for h in headlines[:5] if h]
