"""Pydantic domain models for the First Sentier Bridge Fund Fund predictor."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from first_sentier_bridge_predictor.timezone import now_sgt


class Direction(str, Enum):
    """Four directional buckets for each horizon."""

    MAJOR_UP = "Major Up"
    MILDLY_UP = "Mildly Up"
    MILDLY_DOWN = "Mildly Down"
    MAJOR_DOWN = "Major Down"
    NEUTRAL = "Neutral"


class DataSourceStatus(BaseModel):
    """Health metadata for a single external data source."""

    name: str
    status: str = "ok"  # ok | stale | failed
    last_success_at: str | None = None
    value: str | None = None
    error: str | None = None


class DataQualityFlags(BaseModel):
    """Health flags for each data source group."""

    us_tech: str = "ok"
    spx: str = "ok"
    nvidia_semis: str = "ok"
    tsm_taiwan: str = "ok"
    sk_hynix_korea: str = "ok"
    samsung_korea: str = "ok"
    japan_tech: str = "ok"
    nikkei: str = "ok"
    dxy: str = "ok"
    vix_global_risk: str = "ok"
    aud_usd: str = "ok"
    us_10y: str = "ok"
    real_yields: str = "ok"
    china_asia: str = "ok"
    kospi: str = "ok"
    foreign_flow: str = "ok"
    copper: str = "ok"
    technicals: str = "ok"
    vix_term: str = "ok"
    macro: str = "ok"
    news: str = "ok"
    degraded: bool = False


class FeatureVector(BaseModel):
    """Inputs that drive the tech/connectivity rule engine and ML models."""

    # US tech lead
    us_tech_change_pct: float | None = None
    us_tech_overnight_change_pct: float | None = None
    us_tech_2d_change_pct: float | None = None
    us_tech_3d_change_pct: float | None = None
    us_tech_5d_change_pct: float | None = None
    sp500_change_pct: float | None = None

    # Semiconductors / AI infrastructure
    nvda_change_pct: float | None = None
    nvda_3d_change_pct: float | None = None
    smh_change_pct: float | None = None
    smh_3d_change_pct: float | None = None
    amd_change_pct: float | None = None
    ai_infra_pulse: float | None = None

    # Taiwan / TSMC
    tsm_change_pct: float | None = None
    tsm_3d_change_pct: float | None = None

    # Korea
    sk_hynix_change_pct: float | None = None
    samsung_change_pct: float | None = None
    korea_tech_3d_change_pct: float | None = None
    usd_krw_change_pct: float | None = None
    usd_sgd_change_pct: float | None = None

    # Japan tech
    japan_tech_change_pct: float | None = None
    nikkei_change_pct: float | None = None

    # FX / macro
    dxy_change_pct: float | None = None
    dxy_5d_change_pct: float | None = None
    aud_usd_change_pct: float | None = None
    usd_cnh_change_pct: float | None = None
    usd_twd_change_pct: float | None = None

    # Rates
    us_10y_change_pct: float | None = None
    real_yield_1d_change_pct: float | None = None
    real_yield_5d_change_pct: float | None = None
    real_yield_level: float | None = None

    # Risk / cross-asset
    vix_level: float | None = None
    vix_change_pct: float | None = None
    kospi_change_pct: float | None = None
    hsi_change_pct: float | None = None
    copper_change_pct: float | None = None

    # Relative strength / interaction
    semis_vs_nasdaq: float | None = None
    asian_tech_vs_us: float | None = None
    semis_3d_lead_nasdaq: float | None = None
    semis_3d_lag_nasdaq: float | None = None
    tech_up_dxy_down: float | None = None
    real_yield_falling_tech_rising: float | None = None
    vix_spike_tech_positive: float | None = None
    high_volatility_regime: float | None = None
    foreign_flow_proxy: float | None = None

    # Technicals
    us_tech_rsi_14: float | None = None
    nvda_rsi_14: float | None = None
    smh_rsi_14: float | None = None
    us_tech_ath_distance_pct: float | None = None
    nvda_ath_distance_pct: float | None = None
    smh_ath_distance_pct: float | None = None
    us_tech_volume_ratio: float | None = None
    nvda_volume_ratio: float | None = None

    # Lagged fund returns for ML
    fund_1d_return_pct: float | None = None
    fund_2d_return_pct: float | None = None
    fund_3d_return_pct: float | None = None
    fund_5d_return_pct: float | None = None
    fund_10d_return_pct: float | None = None
    fund_20d_return_pct: float | None = None
    fund_60d_return_pct: float | None = None

    # Macro surprise indices (Citi-style proxies)
    cesi_us: float | None = None
    cesi_asia: float | None = None
    cesi_us_momentum_1m: float | None = None
    cesi_us_momentum_3m: float | None = None
    macro_surprise_flag: float | None = None  # 1.0 on high-impact release days
    cpi_surprise: float | None = None
    ppi_surprise: float | None = None
    nfp_surprise: float | None = None
    ism_surprise: float | None = None

    # VIX term structure / mean reversion
    vix3m: float | None = None
    vix9d: float | None = None
    vvix: float | None = None
    vix_vix3m_spread: float | None = None
    vix_term_slope: float | None = None
    vix_contango_flag: float | None = None  # 1 contango, -1 backwardation, 0 flat
    vix_depth_of_inversion: float | None = None
    vix_20d_ma_distance_pct: float | None = None
    vix_60d_ma_distance_pct: float | None = None
    vix_zscore_20d: float | None = None
    vix_zscore_60d: float | None = None
    days_since_last_vix_spike: float | None = None
    vix_mean_reversion_velocity: float | None = None
    backwardation_rising_vvix: float | None = None  # interaction term

    # Geopolitical risk premiums
    geopolitical_risk_score: float | None = None
    geopolitical_risk_level: str = "Low"
    us_china_tech_tension: float | None = None
    taiwan_strait_risk: float | None = None
    korea_risk: float | None = None
    supply_chain_disruption: float | None = None

    # News & sentiment
    news_sentiment_score: float | None = None
    key_headlines: list[str] = Field(default_factory=list)

    # Computed score before ML
    primary_rule_score: float = 0.0

    # Veto / ML convenience flags
    any_veto: bool = False

    # Metadata
    fetched_at: datetime = Field(default_factory=now_sgt)
    data_as_of: datetime | None = None
    sources: dict[str, Any] = Field(default_factory=dict)
    source_status: list[DataSourceStatus] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class FactorContribution(BaseModel):
    """Human-readable contribution of a single input factor."""

    name: str
    raw_value: float | None = None
    raw_unit: str = ""
    direction: str = "neutral"  # bullish / bearish / neutral
    weight: float = 0.0
    score: float = 0.0
    note: str = ""
    group: str = "Primary"


class HorizonProbabilities(BaseModel):
    """ML probabilities for one horizon."""

    major_up: float = 0.0
    mildly_up: float = 0.0
    mildly_down: float = 0.0
    major_down: float = 0.0


class HorizonPrediction(BaseModel):
    """Direction prediction for a single horizon."""

    horizon_name: str
    horizon_days: int
    primary_bucket: str = Direction.MILDLY_UP.value
    primary_score: float = 0.0
    ml_probabilities: HorizonProbabilities = Field(default_factory=HorizonProbabilities)
    ml_bucket: str = Direction.MILDLY_UP.value
    hybrid_bucket: str = Direction.MILDLY_UP.value
    confidence: float = 0.0
    expected_return_pct: float | None = None
    # Quantile regression 80% confidence interval
    quantile_10_pct: float | None = None
    quantile_50_pct: float | None = None
    quantile_90_pct: float | None = None
    confidence_interval_lower_pct: float | None = None
    confidence_interval_upper_pct: float | None = None
    overall_confidence: float = 0.0  # 0-100
    notes: list[str] = Field(default_factory=list)


class HoldingContext(BaseModel):
    """User's current holding, used for breakeven / drawdown context."""

    current_nav: float | None = None
    holding_cost: float | None = None
    holding_value: float | None = None
    holding_units: float | None = None
    avg_cost_per_unit: float | None = None
    breakeven_nav: float | None = None
    distance_to_breakeven_pct: float | None = None
    unrealised_pl_pct: float | None = None


class FundPrediction(BaseModel):
    """Top-level prediction object for the First Sentier Bridge Fund Fund (SGD)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str | None = None
    prediction_for_date: datetime
    generated_at: datetime = Field(default_factory=now_sgt)
    data_as_of: datetime | None = None
    features: FeatureVector
    primary_rule_score: float = 0.0
    factor_contributions: list[FactorContribution] = Field(default_factory=list)
    horizon_predictions: list[HorizonPrediction] = Field(default_factory=list)
    data_quality_flags: DataQualityFlags = Field(default_factory=DataQualityFlags)
    source_status: list[DataSourceStatus] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    degraded: bool = False
    degraded_sources: list[str] = Field(default_factory=list)
    hard_vetoes: list[str] = Field(default_factory=list)
    macro_surprise_summary: dict[str, Any] = Field(default_factory=dict)
    vix_regime_summary: dict[str, Any] = Field(default_factory=dict)
    geopolitical_risk_summary: dict[str, Any] = Field(default_factory=dict)
    key_headlines: list[str] = Field(default_factory=list)
    ml_available: bool = False
    ml_fallback_reason: str | None = None
    holding_context: HoldingContext | None = None


class Actual(BaseModel):
    """Outcome used for calibration."""

    date: datetime
    fund_return_1d_pct: float | None = None
    fund_return_2d_pct: float | None = None
    fund_return_3d_pct: float | None = None
    fund_return_5d_pct: float | None = None
    fund_return_10d_pct: float | None = None
    fund_return_20d_pct: float | None = None
    fund_return_60d_pct: float | None = None
