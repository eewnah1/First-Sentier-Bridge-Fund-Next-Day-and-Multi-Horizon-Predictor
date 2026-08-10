"""Application configuration via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """All app configuration."""

    model_config = ConfigDict(env_file=".env", extra="ignore")

    app_name: str = "First Sentier Bridge Fund (SGD) Multi-Horizon Direction Predictor"
    app_env: str = "development"
    log_level: str = "INFO"
    tz: str = "Asia/Singapore"

    database_url: str = "sqlite:///./data/first_sentier_bridge_predictor.db"

    # API / UI
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Scheduling
    schedule_daily: bool = True
    daily_run_time: str = "14:35"
    refresh_interval_minutes: int = 15

    # Horizons (in trading days)
    horizons: list[int] = [1, 2, 3, 5, 10, 20, 60]
    horizon_names: dict[int, str] = {
        1: "Next Day",
        2: "Day 2",
        3: "Day 3",
        5: "1 Week",
        10: "2 Weeks",
        20: "1 Month",
        60: "Day 40-60",
    }

    # Direction-bucket thresholds for the primary rule score (0-100)
    bucket_threshold_major_up: float = 70.0
    bucket_threshold_mildly_up: float = 55.0
    bucket_threshold_mildly_down: float = 45.0
    bucket_threshold_major_down: float = 30.0

    # Hybrid threshold: trust the ML bucket when its max probability is at least this.
    ml_override_threshold: float = 0.40

    # Return thresholds used to label training data (SGD balanced Asia ex-Japan fund).
    # Major / mild split per horizon; values are percent. Calibrated to ~1y NAV volatility.
    bucket_return_thresholds: dict[int, list[float]] = {
        1: [1.5, 0.5, -0.5, -1.5],
        2: [2.0, 0.7, -0.7, -2.0],
        3: [2.5, 0.9, -0.9, -2.5],
        5: [3.5, 1.2, -1.2, -3.5],
        10: [5.5, 2.0, -2.0, -5.5],
        20: [8.5, 3.0, -3.0, -8.5],
        60: [14.0, 5.0, -5.0, -14.0],
    }

    # Primary rule weights for a balanced Asia ex-Japan + Singapore bond fund.
    # Equity sleeve (~57%) is led by Taiwan/Asia SMID; bond sleeve (~38%) by SGD rates/bonds.
    weight_us_tech_lead: float = 14.0          # Asia ex-Japan SMID equity lead
    weight_nvidia_semis: float = 12.0          # Taiwan tech / electronics
    weight_ai_infra: float = 5.0               # Taiwan tech momentum pulse
    weight_tsm_taiwan: float = 8.0             # Taiwan SMID electronics
    weight_sk_hynix_korea: float = 6.0         # Korea equity
    weight_japan_tech: float = 9.0             # Singapore government bonds / fixed income
    weight_dxy: float = 6.0
    weight_vix_global_risk: float = 6.0
    weight_aud_usd: float = 4.0                # USD/SGD and AUD/SGD FX
    weight_us_10y: float = 5.0                 # Global / SG bond yield proxy
    weight_china_asia: float = 7.0             # China / HK risk sentiment
    weight_technical_momentum: float = 6.0
    weight_fund_momentum: float = 5.0
    weight_foreign_flow: float = 4.0           # KRW/TWD/SGD FX flow proxy
    weight_asian_tech_vs_us: float = 3.0
    weight_macro_surprise: float = 2.0
    weight_vix_term_structure: float = 3.0
    weight_vix_mean_reversion: float = 2.0
    weight_geopolitical_risk: float = 3.0
    weight_news_sentiment: float = 2.0

    # Quantile regression
    quantile_confidence_level: float = 0.80
    pinball_loss_alpha_downside: float = 0.10
    pinball_loss_alpha_upside: float = 0.90

    # Vetoes (any active degrades the bullish case)
    veto_vix_level: float = 26.0
    veto_vix_change_pct: float = 2.0
    veto_nasdaq_drop_pct: float = -1.5
    veto_semis_drop_pct: float = -2.5
    veto_dxy_rally_pct: float = 0.8
    veto_korea_drop_pct: float = -3.0
    veto_krw_rally_pct: float = 0.8
    veto_rsi_high: float = 72.0
    veto_ath_distance_pct: float = -0.5
    veto_tech_drop_vix_spike: bool = True

    # News / calendar / macro API keys (optional fallbacks)
    newsapi_api_key: str = ""
    marketaux_api_key: str = ""
    fred_api_key: str = ""
    alphavantage_api_key: str = ""

    # Data staleness thresholds (minutes)
    market_data_max_age_minutes: int = 90
    news_max_age_minutes: int = 360

    # Optional user holding context for dashboard / breakeven analysis
    holding_cost: float | None = None
    holding_value: float | None = None
    holding_units: float | None = None

    # Fund NAV history (used to compute lagged fund returns for the ML model)
    fund_nav_path: Path = Path("notebooks/data/first_sentier_unit_prices.xlsx")

    data_dir: Path = Path("data")

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def ml_model_dir(self) -> Path:
        path = self.data_dir / "ml_models"
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings(env_file: str | None = None, **overrides) -> Settings:
    kwargs = {}
    if env_file:
        kwargs["_env_file"] = env_file
    return Settings(**kwargs, **overrides)
