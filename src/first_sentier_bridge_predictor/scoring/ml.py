"""Multi-horizon ML confirmation + quantile regression layer."""

from __future__ import annotations

import json
import math
import pickle
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from first_sentier_bridge_predictor.backtest.historical_features import (
    HistoricalFeatureBuilder,
)
from first_sentier_bridge_predictor.config import Settings, get_settings
from first_sentier_bridge_predictor.logging_config import get_logger
from first_sentier_bridge_predictor.models import FeatureVector, HorizonProbabilities

logger = get_logger(__name__)

FEATURES: list[str] = [
    "us_tech_change_pct",
    "us_tech_overnight_change_pct",
    "us_tech_2d_change_pct",
    "us_tech_3d_change_pct",
    "us_tech_5d_change_pct",
    "sp500_change_pct",
    "nvda_change_pct",
    "nvda_3d_change_pct",
    "smh_change_pct",
    "smh_3d_change_pct",
    "amd_change_pct",
    "ai_infra_pulse",
    "tsm_change_pct",
    "tsm_3d_change_pct",
    "sk_hynix_change_pct",
    "samsung_change_pct",
    "korea_tech_3d_change_pct",
    "japan_tech_change_pct",
    "nikkei_change_pct",
    "usd_krw_change_pct",
    "usd_sgd_change_pct",
    "dxy_change_pct",
    "dxy_5d_change_pct",
    "aud_usd_change_pct",
    "usd_cnh_change_pct",
    "usd_twd_change_pct",
    "us_10y_change_pct",
    "real_yield_1d_change_pct",
    "real_yield_5d_change_pct",
    "real_yield_level",
    "vix_level",
    "vix_change_pct",
    "vix3m",
    "vix9d",
    "vvix",
    "vix_vix3m_spread",
    "vix_term_slope",
    "vix_contango_flag",
    "vix_depth_of_inversion",
    "vix_20d_ma_distance_pct",
    "vix_60d_ma_distance_pct",
    "vix_zscore_20d",
    "vix_zscore_60d",
    "days_since_last_vix_spike",
    "vix_mean_reversion_velocity",
    "backwardation_rising_vvix",
    "kospi_change_pct",
    "hsi_change_pct",
    "copper_change_pct",
    "semis_vs_nasdaq",
    "asian_tech_vs_us",
    "semis_3d_lead_nasdaq",
    "semis_3d_lag_nasdaq",
    "tech_up_dxy_down",
    "real_yield_falling_tech_rising",
    "vix_spike_tech_positive",
    "high_volatility_regime",
    "foreign_flow_proxy",
    "cesi_us",
    "cesi_asia",
    "cesi_us_momentum_1m",
    "macro_surprise_flag",
    "us_china_tech_tension",
    "taiwan_strait_risk",
    "korea_risk",
    "supply_chain_disruption",
    "geopolitical_risk_score",
    "news_sentiment_score",
    "us_tech_rsi_14",
    "nvda_rsi_14",
    "smh_rsi_14",
    "us_tech_ath_distance_pct",
    "nvda_ath_distance_pct",
    "smh_ath_distance_pct",
    "fund_1d_return_pct",
    "fund_2d_return_pct",
    "fund_3d_return_pct",
    "fund_5d_return_pct",
    "fund_10d_return_pct",
    "fund_20d_return_pct",
    "fund_60d_return_pct",
]


def _safe(value: float | None, default: float = 0.0) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    return float(value)


def _label_for_return(ret: float, thresholds: list[float]) -> int:
    """Class label: 0=Major Up, 1=Mildly Up, 2=Mildly Down, 3=Major Down."""
    major_up, mildly_up, mildly_down, major_down = thresholds
    if ret >= major_up:
        return 0
    if ret >= mildly_up:
        return 1
    if ret <= major_down:
        return 3
    if ret <= mildly_down:
        return 2
    if ret < 0:
        return 2
    return 1


def build_training_data(
    fund_df: pd.DataFrame | None = None,
    fund_col: str = "nav",
    settings: Settings | None = None,
    period: str = "5y",
    cache_path: str | None = None,
) -> pd.DataFrame:
    """Build a labelled feature DataFrame for ML training."""
    settings = settings or get_settings()
    builder = HistoricalFeatureBuilder(period=period, cache_path=cache_path)
    features = builder.build()

    if fund_df is None:
        us_tech = builder.close_df.get("AAXJ") or builder.close_df.get("EWT")
        sg_bond = builder.close_df.get("A35.SI") or builder.close_df.get("^TNX")
        taiwan = builder.close_df.get("EWT") or builder.close_df.get("^TWII")
        korea = builder.close_df.get("EWY") or builder.close_df.get("^KS11")
        sti = builder.close_df.get("^STI") or builder.close_df.get("EWS")
        synth = (
            0.45 * us_tech
            + 0.20 * sti
            + 0.15 * sg_bond
            + 0.10 * taiwan
            + 0.10 * korea
        )
        if synth.empty:
            raise RuntimeError("No data to build synthetic target")
        fund = pd.DataFrame({"nav": synth})
    else:
        fund = fund_df[[fund_col]].rename(columns={fund_col: "nav"})
        fund.index = pd.to_datetime(fund.index).tz_localize(None)

    fund = fund.sort_index()
    nav = fund["nav"]
    for h in settings.horizons:
        features[f"fund_return_{h}d_pct"] = (nav.shift(-h) / nav - 1.0) * 100.0
        features[f"fund_{h}d_return_pct"] = nav.pct_change(periods=h, fill_method=None) * 100.0

    features["fund_2d_return_pct"] = nav.pct_change(periods=2, fill_method=None) * 100.0
    features["fund_return_2d_pct"] = (nav.shift(-2) / nav - 1.0) * 100.0

    return features


class MultiHorizonML:
    """Train and serve one 4-class classifier + quantile regressors per horizon."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.model_dir = self.settings.ml_model_dir
        self.models: dict[int, Any] = {}
        self.scalers: dict[int, StandardScaler] = {}
        self.feature_importance_map: dict[int, dict[str, float]] = {}
        self.quantile_models: dict[int, dict[str, Any]] = {}
        self.quantile_scalers: dict[int, StandardScaler] = {}
        self.quantile_calibration: dict[int, dict[str, float]] = {}

    def _train_classifier(self, df: pd.DataFrame, horizon: int, n_splits: int = 4) -> Any:
        target_col = f"fund_return_{horizon}d_pct"
        thresholds = self.settings.bucket_return_thresholds.get(
            horizon, [2.0, 0.7, -0.7, -2.0]
        )
        df = df.dropna(subset=[target_col]).copy()
        if df.empty:
            raise ValueError(f"No labelled rows for horizon {horizon}")
        df["label"] = df[target_col].apply(lambda r: _label_for_return(r, thresholds))

        x = df[FEATURES].fillna(0.0)
        y = df["label"].astype(int)

        if len(df) < 50 or y.nunique() < 2:
            raise ValueError("insufficient data")

        scaler = StandardScaler().fit(x.values)
        x_scaled = scaler.transform(x.values)

        n_classes = int(y.nunique())
        models_to_try = [
            ("lgbm", self._lgbm(num_classes=n_classes) if n_classes > 1 else None),
            ("xgb", self._xgb()),
            ("hist", HistGradientBoostingClassifier(max_iter=200, random_state=42)),
            ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ]

        best_name, best_model = None, None
        best_score = -1.0
        for name, model in models_to_try:
            if model is None:
                continue
            try:
                scores = []
                tscv = TimeSeriesSplit(n_splits=min(n_splits, max(2, len(df) // 30)))
                for tr, te in tscv.split(x_scaled):
                    model.fit(x_scaled[tr], y.iloc[tr])
                    scores.append(float(model.score(x_scaled[te], y.iloc[te])))
                avg = float(np.mean(scores))
                if avg > best_score:
                    best_score = avg
                    best_name, best_model = name, model
            except Exception as exc:  # noqa: BLE001
                logger.debug("%s failed for horizon %d: %s", name, horizon, exc)
                continue

        if best_model is None:
            raise RuntimeError("No ML classifier succeeded")

        best_model.fit(x_scaled, y)
        self.models[horizon] = best_model
        self.scalers[horizon] = scaler
        self.feature_importance_map[horizon] = self._feature_importances(best_model, x.columns, x, y)
        logger.info("ML classifier horizon %d -> %s (CV acc %.3f)", horizon, best_name, best_score)
        return best_model

    def _train_quantile(self, df: pd.DataFrame, horizon: int, n_splits: int = 4) -> dict[str, Any]:
        target_col = f"fund_return_{horizon}d_pct"
        df = df.dropna(subset=[target_col]).copy()
        if len(df) < 50:
            raise ValueError(f"insufficient rows for quantile horizon {horizon}")

        x = df[FEATURES].fillna(0.0)
        y = df[target_col]
        quantiles = {
            "lower": self.settings.pinball_loss_alpha_downside,
            "median": 0.5,
            "upper": self.settings.pinball_loss_alpha_upside,
        }

        scaler = StandardScaler().fit(x.values)
        x_scaled = scaler.transform(x.values)

        fitted: dict[str, Any] = {}
        for qname, alpha in quantiles.items():
            try:
                model = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=alpha,
                    max_iter=200,
                    random_state=42,
                )
                scores = []
                tscv = TimeSeriesSplit(n_splits=min(n_splits, max(2, len(df) // 30)))
                for tr, te in tscv.split(x_scaled):
                    model.fit(x_scaled[tr], y.iloc[tr])
                    scores.append(float(model.score(x_scaled[te], y.iloc[te])))
                avg = float(np.mean(scores))
                model.fit(x_scaled, y)
                fitted[qname] = model
                logger.debug("Quantile %s horizon %d fitted (CV R2 %.3f)", qname, horizon, avg)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Quantile %s horizon %d failed: %s", qname, horizon, exc)

        if not fitted:
            raise RuntimeError("No quantile models succeeded")

        self.quantile_models[horizon] = fitted
        self.quantile_scalers[horizon] = scaler

        # Calibrate interval width so historical coverage is closer to 80%.
        try:
            lower_pred = fitted["lower"].predict(x_scaled)
            median_pred = fitted["median"].predict(x_scaled)
            upper_pred = fitted["upper"].predict(x_scaled)
            stack = np.column_stack((lower_pred, median_pred, upper_pred))
            lower_pred = np.min(stack, axis=1)
            median_pred = np.median(stack, axis=1)
            upper_pred = np.max(stack, axis=1)
            residuals = y.values - median_pred
            lower_dist = np.maximum(median_pred - lower_pred, 1e-6)
            upper_dist = np.maximum(upper_pred - median_pred, 1e-6)
            scales = np.where(
                residuals < 0,
                np.abs(residuals) / lower_dist,
                residuals / upper_dist,
            )
            scale_factor = float(np.percentile(scales, 80))
            if not np.isfinite(scale_factor) or scale_factor < 1.0:
                scale_factor = 1.0
            scale_factor = min(scale_factor, 5.0)
            self.quantile_calibration[horizon] = {"scale_factor": scale_factor}
        except Exception as exc:  # noqa: BLE001
            logger.debug("Quantile calibration failed for horizon %d: %s", horizon, exc)
            self.quantile_calibration[horizon] = {"scale_factor": 1.0}

        return fitted

    def _lgbm(self, num_classes: int = 4):
        try:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=16,
                objective="multiclass",
                num_class=num_classes,
                class_weight="balanced",
                random_state=42,
                verbosity=-1,
            )
        except Exception:  # noqa: BLE001
            return None

    def _xgb(self):
        try:
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=4,
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=42,
            )
        except Exception:  # noqa: BLE001
            return None

    def _feature_importances(
        self,
        model: Any,
        columns: pd.Index,
        x: pd.DataFrame | None = None,
        y: pd.Series | None = None,
    ) -> dict[str, float]:
        try:
            if hasattr(model, "feature_importances_"):
                imps = model.feature_importances_
            elif hasattr(model, "coef_"):
                imps = np.linalg.norm(model.coef_, axis=0)
            elif x is not None and y is not None:
                imps = x.corrwith(y).abs().fillna(0.0).values
            else:
                return {}
            total = float(np.sum(imps)) or 1.0
            return {c: float(v / total) for c, v in zip(columns, imps, strict=False)}
        except Exception:  # noqa: BLE001
            return {}

    def train(
        self,
        df: pd.DataFrame | None = None,
        fund_df: pd.DataFrame | None = None,
        n_splits: int = 4,
    ) -> None:
        """Train classifiers and quantile regressors per horizon."""
        if df is None:
            cache = str(self.model_dir / "market_cache.parquet")
            df = build_training_data(fund_df=fund_df, settings=self.settings, cache_path=cache)
        for h in self.settings.horizons:
            try:
                self._train_classifier(df, h, n_splits=n_splits)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not train classifier for horizon %d: %s", h, exc)
            try:
                self._train_quantile(df, h, n_splits=n_splits)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not train quantile for horizon %d: %s", h, exc)
        self.save()

    def _to_array(self, fv: FeatureVector) -> np.ndarray:
        row = {name: _safe(getattr(fv, name)) for name in FEATURES}
        return np.array([row[name] for name in FEATURES]).reshape(1, -1)

    def predict(self, fv: FeatureVector, horizons: list[int] | None = None) -> dict[int, HorizonProbabilities]:
        self.load()
        horizons = horizons or self.settings.horizons
        result: dict[int, HorizonProbabilities] = {}
        for h in horizons:
            model = self.models.get(h)
            if model is None:
                score = _safe(fv.primary_rule_score, 50.0) / 100.0
                result[h] = HorizonProbabilities(
                    major_up=max(0.0, min(0.5, score - 0.25)),
                    mildly_up=max(0.0, min(0.5, 0.75 - abs(score - 0.5))),
                    mildly_down=max(0.0, min(0.5, abs(score - 0.5) - 0.25)),
                    major_down=max(0.0, min(0.5, 0.75 - score)),
                )
                continue
            x = self._to_array(fv)
            try:
                scaler = self.scalers.get(h)
                if scaler is not None:
                    x = scaler.transform(x)
                proba = model.predict_proba(x)[0]
                classes = list(getattr(model, "classes_", [0, 1, 2, 3]))
                prob_map = {int(c): float(p) for c, p in zip(classes, proba, strict=False)}
                total = sum(prob_map.values()) or 1.0
                result[h] = HorizonProbabilities(
                    major_up=round(prob_map.get(0, 0.0) / total, 4),
                    mildly_up=round(prob_map.get(1, 0.0) / total, 4),
                    mildly_down=round(prob_map.get(2, 0.0) / total, 4),
                    major_down=round(prob_map.get(3, 0.0) / total, 4),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("ML predict failed for horizon %d: %s", h, exc)
                result[h] = HorizonProbabilities()
                continue
        return result

    def predict_quantiles(self, fv: FeatureVector, horizon: int) -> dict[str, float]:
        """Return 10th / 50th / 90th percentile return forecasts for a horizon."""
        self.load()
        fitted = self.quantile_models.get(horizon)
        if not fitted:
            th = self.settings.bucket_return_thresholds.get(horizon, [2.0, 0.7, -0.7, -2.0])
            major_up, _, _, major_down = th
            score = _safe(fv.primary_rule_score, 50.0)
            slope = (score - 50.0) / 50.0
            return {
                "lower": round(float(major_down) * max(0.5, 1.0 - abs(slope)), 3),
                "median": round(float(major_up + major_down) / 2.0 * slope, 3),
                "upper": round(float(major_up) * max(0.5, 1.0 - abs(slope)), 3),
            }
        x = self._to_array(fv)
        try:
            scaler = self.quantile_scalers.get(horizon)
            if scaler is not None:
                x = scaler.transform(x)
            preds = {qname: float(model.predict(x)[0]) for qname, model in fitted.items()}
            cal = self.quantile_calibration.get(horizon, {})
            scale_factor = cal.get("scale_factor", 1.0)
            if scale_factor != 1.0:
                median = preds.get("median", 0.0)
                lower = preds.get("lower", median)
                upper = preds.get("upper", median)
                lower_dist = max(median - lower, 0.0)
                upper_dist = max(upper - median, 0.0)
                preds["lower"] = median - scale_factor * lower_dist
                preds["upper"] = median + scale_factor * upper_dist
                values = sorted([preds["lower"], median, preds["upper"]])
                preds["lower"], preds["median"], preds["upper"] = values[0], values[1], values[2]
            return preds
        except Exception as exc:  # noqa: BLE001
            logger.warning("Quantile predict failed for horizon %d: %s", horizon, exc)
            return {"lower": None, "median": None, "upper": None}

    def is_available(self) -> bool:
        """Return True if at least one horizon classifier is loaded."""
        self.load()
        return bool(self.models)

    def feature_importances(self, horizon: int | None = None) -> list[dict[str, Any]]:
        """Return feature importances for a horizon or all horizons."""
        self.load()
        if horizon is not None:
            return [
                {"horizon": horizon, "feature": k, "importance": round(v, 5)}
                for k, v in self.feature_importance_map.get(horizon, {}).items()
            ]
        rows = []
        for h, imps in sorted(self.feature_importance_map.items()):
            for k, v in imps.items():
                rows.append({"horizon": h, "feature": k, "importance": round(v, 5)})
        return rows

    def save(self) -> None:
        payload = {
            "models": self.models,
            "scalers": self.scalers,
            "feature_importance_map": self.feature_importance_map,
            "quantile_models": self.quantile_models,
            "quantile_scalers": self.quantile_scalers,
            "quantile_calibration": self.quantile_calibration,
        }
        try:
            with open(self.model_dir / "ml_models.pkl", "wb") as f:
                pickle.dump(payload, f)
            with open(self.model_dir / "feature_importances.json", "w") as f:
                json.dump(self.feature_importance_map, f, indent=2, default=str)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to save ML models: %s", exc)

    def load(self) -> None:
        if self.models:
            return
        model_path = self.model_dir / "ml_models.pkl"
        try:
            with open(model_path, "rb") as f:
                payload = pickle.load(f)
            self.models = payload.get("models", {})
            self.scalers = payload.get("scalers", {})
            self.feature_importance_map = payload.get("feature_importance_map", {})
            self.quantile_models = payload.get("quantile_models", {})
            self.quantile_scalers = payload.get("quantile_scalers", {})
            self.quantile_calibration = payload.get("quantile_calibration", {})
        except Exception:  # noqa: BLE001
            pass
