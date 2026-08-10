"""Build the First Sentier Bridge Fund FeatureVector from fetched market data."""

from __future__ import annotations

import contextlib
import math

import pandas as pd

from first_sentier_bridge_predictor.config import Settings, get_settings
from first_sentier_bridge_predictor.data.fetchers import (
    AMD,
    AUD_USD,
    CNH,
    COPPER,
    DXY,
    HSI,
    JAPAN_TECH,
    KOSPI,
    KRW,
    NIKKEI,
    NVDA,
    REAL_YIELD_PROXIES,
    SAMSUNG,
    SEMIS,
    SK_HYNIX,
    SPX,
    TSM,
    TWD,
    US_TECH,
    VIX,
    DataFetcher,
    FetchResult,
    _ath_distance,
    _extract_close,
    _first_valid,
    _latest_change,
    _n_day_change,
    _rsi,
)
from first_sentier_bridge_predictor.logging_config import get_logger
from first_sentier_bridge_predictor.models import DataQualityFlags, DataSourceStatus, FeatureVector
from first_sentier_bridge_predictor.scoring.features_extras import (
    _build_geopolitical_features,
    _build_macro_features,
    _build_news_features,
    _build_vix_term_features,
)

logger = get_logger(__name__)


def _n(v: float | None) -> float:
    """Return v as a finite float, defaulting to 0.0 for None or NaN."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return 0.0
    return float(v)


def _series_from_result(result: FetchResult | None, ticker: str) -> pd.Series:
    """Extract a close series from a FetchResult."""
    if result is None or result.status != "ok":
        return pd.Series(dtype=float)
    df = result.data.get("df")
    if df is None or df.empty:
        return pd.Series(dtype=float)
    return _extract_close(df, ticker)


def _best_series(result: FetchResult | None, tickers: list[str]) -> pd.Series:
    if result is None or result.status != "ok":
        return pd.Series(dtype=float)
    df = result.data.get("df")
    if df is None or df.empty:
        return pd.Series(dtype=float)
    return _first_valid(df, tickers)


def _last(s: pd.Series) -> float | None:
    if s.empty:
        return None
    val = s.iloc[-1]
    return None if pd.isna(val) else float(val)


def _last_change(s: pd.Series) -> float | None:
    return _latest_change(s)


def _change_n(s: pd.Series, n: int) -> float | None:
    return _n_day_change(s, n)


def _rsi_last(s: pd.Series) -> float | None:
    rsi = _rsi(s).dropna()
    return float(rsi.iloc[-1]) if not rsi.empty else None


def _load_fund_returns(settings: Settings) -> dict[int, float | None]:
    """Load the latest lagged fund returns from the configured NAV history file."""
    path = settings.fund_nav_path
    if path is None or not path.exists():
        return {}
    try:
        df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
        date_col = [c for c in df.columns if "date" in c.lower()][0]
        price_col = [c for c in df.columns if "price" in c.lower() or "nav" in c.lower()][0]
        df[date_col] = pd.to_datetime(df[date_col], format="%d %b %Y", errors="coerce")
        df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
        nav = pd.to_numeric(df[price_col], errors="coerce").dropna()
        returns: dict[int, float | None] = {}
        for h in settings.horizons:
            if len(nav) > h:
                returns[h] = float((nav.iloc[-1] / nav.iloc[-1 - h] - 1.0) * 100.0)
            else:
                returns[h] = None
        return returns
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not load fund NAV from %s: %s", path, exc)
        return {}


def _build_source_status(
    results: dict[str, FetchResult], flags: DataQualityFlags
) -> list[DataSourceStatus]:
    """Flatten FetchResult objects into dashboard health rows."""
    rows = []
    for name, res in results.items():
        status = res.status
        if getattr(flags, name, "ok") == "stale":
            status = "stale"
        rows.append(
            DataSourceStatus(
                name=name,
                status=status,
                last_success_at=res.last_success_at,
                value=res.value,
                error=res.error,
            )
        )
    return rows


def _build_data_quality_flags(results: dict[str, FetchResult]) -> DataQualityFlags:
    flags = DataQualityFlags()
    degraded = False
    for name, res in results.items():
        if res.status != "ok":
            with contextlib.suppress(Exception):
                setattr(flags, name, res.status)
            if res.status in ("stale", "failed"):
                degraded = True
    flags.degraded = degraded
    return flags


def build_features(
    raw: dict[str, FetchResult] | None = None,
    settings: Settings | None = None,
) -> tuple[FeatureVector, DataQualityFlags]:
    """Build a FeatureVector from fetched market data."""
    settings = settings or get_settings()
    if raw is None:
        raw = DataFetcher(settings).fetch_all()

    fv = FeatureVector()

    # Core series
    us_tech = _best_series(raw.get("us_tech"), US_TECH)
    spx = _best_series(raw.get("spx"), SPX)
    nvda = _best_series(raw.get("nvidia_semis"), NVDA + SEMIS)
    smh = _best_series(raw.get("nvidia_semis"), SEMIS)
    amd = _best_series(raw.get("nvidia_semis"), AMD)
    tsm = _best_series(raw.get("tsm_taiwan"), TSM)
    sk_hynix = _best_series(raw.get("sk_hynix_korea"), SK_HYNIX)
    samsung = _best_series(raw.get("samsung_korea"), SAMSUNG)
    japan_tech = _best_series(raw.get("japan_tech"), JAPAN_TECH)
    nikkei = _best_series(raw.get("nikkei"), NIKKEI)
    dxy = _best_series(raw.get("dxy"), DXY)
    vix = _best_series(raw.get("vix_global_risk"), VIX)
    aud = _best_series(raw.get("aud_usd"), AUD_USD)
    tnx = _best_series(raw.get("us_10y"), ["^TNX"])
    tips = _best_series(raw.get("real_yields"), REAL_YIELD_PROXIES)
    hsi = _best_series(raw.get("china_asia"), HSI)
    cnh = _best_series(raw.get("china_asia"), CNH)
    kospi = _best_series(raw.get("kospi"), KOSPI)
    krw = _best_series(raw.get("foreign_flow"), KRW)
    twd = _best_series(raw.get("foreign_flow"), TWD)
    sgd = _best_series(raw.get("foreign_flow"), ["SGD=X"])
    copper = _best_series(raw.get("copper"), COPPER)

    # US tech lead
    fv.us_tech_change_pct = _last_change(us_tech)
    fv.us_tech_overnight_change_pct = fv.us_tech_change_pct
    fv.us_tech_2d_change_pct = _change_n(us_tech, 2)
    fv.us_tech_3d_change_pct = _change_n(us_tech, 3)
    fv.us_tech_5d_change_pct = _change_n(us_tech, 5)
    fv.sp500_change_pct = _last_change(spx)

    # Semiconductors / AI infrastructure
    fv.nvda_change_pct = _last_change(nvda)
    fv.nvda_3d_change_pct = _change_n(nvda, 3)
    fv.smh_change_pct = _last_change(smh)
    fv.smh_3d_change_pct = _change_n(smh, 3)
    fv.amd_change_pct = _last_change(amd)
    if fv.nvda_change_pct is not None and fv.smh_change_pct is not None:
        fv.ai_infra_pulse = 0.5 * fv.nvda_change_pct + 0.5 * fv.smh_change_pct

    # Taiwan
    fv.tsm_change_pct = _last_change(tsm)
    fv.tsm_3d_change_pct = _change_n(tsm, 3)

    # Korea
    fv.sk_hynix_change_pct = _last_change(sk_hynix)
    fv.samsung_change_pct = _last_change(samsung)
    sk3 = _change_n(sk_hynix, 3)
    sam3 = _change_n(samsung, 3)
    if sk3 is not None or sam3 is not None:
        values = [v for v in (sk3, sam3) if v is not None]
        fv.korea_tech_3d_change_pct = sum(values) / len(values)
    fv.usd_krw_change_pct = _last_change(krw)
    fv.usd_sgd_change_pct = _last_change(sgd)

    # Japan
    fv.japan_tech_change_pct = _last_change(japan_tech)
    fv.nikkei_change_pct = _last_change(nikkei)

    # FX / macro
    fv.dxy_change_pct = _last_change(dxy)
    fv.dxy_5d_change_pct = _change_n(dxy, 5)
    fv.aud_usd_change_pct = _last_change(aud)
    fv.usd_cnh_change_pct = _last_change(cnh)
    fv.usd_twd_change_pct = _last_change(twd)

    # Rates
    fv.us_10y_change_pct = _last_change(tnx)
    if not tips.empty:
        fv.real_yield_level = float(tips.iloc[-1])
        fv.real_yield_1d_change_pct = -_n(_last_change(tips))
        fv.real_yield_5d_change_pct = -_n(_change_n(tips, 5))

    # Risk / cross-asset
    fv.vix_level = _last(vix)
    fv.vix_change_pct = _last_change(vix)
    fv.kospi_change_pct = _last_change(kospi)
    fv.hsi_change_pct = _last_change(hsi)
    fv.copper_change_pct = _last_change(copper)

    # Relative strength / interaction
    if fv.smh_change_pct is not None and fv.us_tech_change_pct is not None:
        fv.semis_vs_nasdaq = fv.smh_change_pct - fv.us_tech_change_pct
    if fv.us_tech_3d_change_pct is not None and fv.smh_3d_change_pct is not None:
        lag = fv.us_tech_3d_change_pct - fv.smh_3d_change_pct
        fv.semis_3d_lag_nasdaq = max(0.0, lag)
        fv.semis_3d_lead_nasdaq = max(0.0, -lag)
    asian_tech_components = []
    for v in (fv.tsm_change_pct, fv.sk_hynix_change_pct, fv.samsung_change_pct, fv.amd_change_pct):
        if v is not None:
            asian_tech_components.append(v)
    if asian_tech_components and fv.us_tech_change_pct is not None:
        fv.asian_tech_vs_us = sum(asian_tech_components) / len(asian_tech_components) - fv.us_tech_change_pct

    t = _n(fv.us_tech_change_pct)
    d = _n(fv.dxy_change_pct)
    ry = _n(fv.real_yield_1d_change_pct)
    v = _n(fv.vix_change_pct)
    fv.tech_up_dxy_down = max(0.0, t) * max(0.0, -d)
    fv.real_yield_falling_tech_rising = max(0.0, -ry) * max(0.0, t)
    fv.vix_spike_tech_positive = max(0.0, v) * max(0.0, t)
    fv.high_volatility_regime = 1.0 if (fv.vix_level is not None and fv.vix_level > 20.0) else 0.0

    # Foreign flow proxy: stronger KRW/TWD/SGD (lower USD) + stronger KOSPI = inflows.
    krw_ch = _n(fv.usd_krw_change_pct)
    twd_ch = _n(fv.usd_twd_change_pct)
    sgd_ch = _n(fv.usd_sgd_change_pct)
    kospi_ch = _n(fv.kospi_change_pct)
    fv.foreign_flow_proxy = -0.4 * krw_ch - 0.3 * twd_ch - 0.2 * sgd_ch + 0.3 * kospi_ch

    # Technicals
    if not us_tech.empty:
        fv.us_tech_rsi_14 = _rsi_last(us_tech)
        fv.us_tech_ath_distance_pct = _ath_distance(us_tech)
    if not nvda.empty:
        fv.nvda_rsi_14 = _rsi_last(nvda)
        fv.nvda_ath_distance_pct = _ath_distance(nvda)
    if not smh.empty:
        fv.smh_rsi_14 = _rsi_last(smh)
        fv.smh_ath_distance_pct = _ath_distance(smh)

    # VIX term structure, macro surprises, geopolitical risk, news sentiment
    _build_vix_term_features(fv, raw)
    _build_macro_features(fv, raw)
    _build_geopolitical_features(fv)
    _build_news_features(fv, raw)

    # Lagged fund returns from the uploaded NAV history, if available.
    fund_returns = _load_fund_returns(settings)
    for h, ret in fund_returns.items():
        if ret is not None:
            setattr(fv, f"fund_{h}d_return_pct", ret)

    # Source status
    flags = _build_data_quality_flags(raw)
    fv.source_status = _build_source_status(raw, flags)
    fv.errors = [r.error for r in raw.values() if r and r.error]

    return fv, flags
