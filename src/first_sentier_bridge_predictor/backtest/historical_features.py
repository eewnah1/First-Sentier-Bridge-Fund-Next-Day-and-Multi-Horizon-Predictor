"""Point-in-time feature builder for historical backtests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Market ticker universe used for historical feature building.
# First Sentier Bridge Fund proxies.
PRICE_TICKERS: dict[str, str] = {
    "us_tech": "AAXJ",
    "qqq": "EWT",
    "spx": "^STI",
    "spy": "EWS",
    "nvda": "EWT",
    "smh": "^TWII",
    "soxx": "SMH",
    "amd": "EPHE",
    "tsm": "EWT",
    "sk_hynix": "EWY",
    "samsung": "EWS",
    "murata": "A35.SI",
    "ewj": "EWH",
    "nikkei": "^STI",
    "dxy": "DX-Y.NYB",
    "uup": "UUP",
    "vix": "^VIX",
    "vix3m": "^VIX3M",
    "vix9d": "^VIX9D",
    "vvix": "^VVIX",
    "tips": "TIP",
    "stip": "STIP",
    "tnx": "^TNX",
    "cnh": "CNH=X",
    "hsi": "^HSI",
    "kospi": "^KS11",
    "krw": "KRW=X",
    "twd": "TWD=X",
    "copper": "HG=F",
    "aud": "SGD=X",
}


def _download_prices(tickers: list[str], period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    import yfinance as yf

    try:
        df = yf.download(
            tickers=tickers,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=True,
            threads=True,
        )
        if df.empty:
            raise ValueError("empty frame")
        return df
    except Exception:  # noqa: BLE001
        frames: list[pd.DataFrame] = []
        for t in tickers:
            try:
                hist = yf.Ticker(t).history(period=period, interval=interval, auto_adjust=True)
                if not hist.empty:
                    frames.append(hist[["Close"]].rename(columns={"Close": t}))
            except Exception:  # noqa: BLE001
                continue
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, axis=1)


def _extract_close(df: pd.DataFrame, ticker: str) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex) and ("Close", ticker) in df.columns:
        return df[("Close", ticker)].rename(ticker)
    if ticker in df.columns:
        return df[ticker].rename(ticker)
    for col in df.columns:
        if (isinstance(col, tuple) and ticker in col) or col == ticker:
            return df[col].rename(ticker)
    return pd.Series(dtype=float)


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gains = delta.where(delta > 0, 0.0)
    losses = (-delta.where(delta < 0, 0.0)).astype(float)
    avg_gain = gains.rolling(window=period, min_periods=1).mean()
    avg_loss = losses.rolling(window=period, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _col(df: pd.DataFrame, ticker: str) -> pd.Series:
    if ticker in df.columns:
        return df[ticker]
    return pd.Series(np.nan, index=df.index)


def _best(df: pd.DataFrame, tickers: list[str]) -> pd.Series:
    for t in tickers:
        s = _col(df, t)
        if s.notna().any():
            return s
    return pd.Series(np.nan, index=df.index)


def _ret(s: pd.Series, n: int = 1) -> pd.Series:
    return s.pct_change(periods=n, fill_method=None) * 100.0


class HistoricalFeatureBuilder:
    """Build historical FeatureVector rows for a given set of dates."""

    def __init__(self, period: str = "5y", cache_path: str | None = None):
        self.cache_path = cache_path
        close_df = self._load_or_download(period)
        self.close_df = close_df
        self.derived = self._precompute(close_df)

    def _load_or_download(self, period: str) -> pd.DataFrame:
        if self.cache_path:
            try:
                df = pd.read_parquet(self.cache_path)
                if not df.empty:
                    return df
            except Exception:  # noqa: BLE001
                pass

        tickers = list(dict.fromkeys(PRICE_TICKERS.values()))
        raw = _download_prices(tickers, period=period)
        if raw.empty:
            raise RuntimeError("No historical market data downloaded")

        closes: dict[str, pd.Series] = {}
        for t in tickers:
            s = _extract_close(raw, t)
            if not s.empty:
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                closes[t] = s

        close_df = pd.DataFrame(closes)
        close_df = close_df.replace(0, np.nan)
        if self.cache_path:
            Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
            close_df.to_parquet(self.cache_path)
        return close_df

    def _precompute(self, close_df: pd.DataFrame) -> pd.DataFrame:
        close_df.index = pd.to_datetime(close_df.index).tz_localize(None).normalize()

        us_tech = _best(close_df, ["AAXJ", "EWT", "^TWII", "EPHE"])
        spx = _best(close_df, ["^STI", "EWS"])
        nvda = _best(close_df, ["EWT", "^TWII"])
        smh = _best(close_df, ["^TWII", "SMH", "SOXX"])
        amd = _best(close_df, ["EPHE", "EWH", "EWS"])
        tsm = _best(close_df, ["EWT", "^TWII"])
        sk_hynix = _best(close_df, ["EWY", "^KS11"])
        samsung = _best(close_df, ["EWS", "^STI", "EWH"])
        sg_bond = _best(close_df, ["A35.SI", "^TNX"])
        sti = _best(close_df, ["^STI", "EWS"])
        dxy = _best(close_df, ["DX-Y.NYB", "UUP"])
        vix = _col(close_df, "^VIX")
        vix3m = _col(close_df, "^VIX3M")
        vix9d = _col(close_df, "^VIX9D")
        vvix = _col(close_df, "^VVIX")
        tips = _best(close_df, ["TIP", "STIP"])
        tnx = _col(close_df, "^TNX")
        hsi = _col(close_df, "^HSI")
        cnh = _col(close_df, "CNH=X")
        kospi = _col(close_df, "^KS11")
        krw = _col(close_df, "KRW=X")
        twd = _col(close_df, "TWD=X")
        sgd = _best(close_df, ["SGD=X", "AUDSGD=X"])
        copper = _col(close_df, "HG=F")
        aud = _col(close_df, "SGD=X")

        us1 = _ret(us_tech, 1)
        us2 = _ret(us_tech, 2)
        us3 = _ret(us_tech, 3)
        us5 = _ret(us_tech, 5)
        sp1 = _ret(spx, 1)
        nv1 = _ret(nvda, 1)
        nv3 = _ret(nvda, 3)
        sm1 = _ret(smh, 1)
        sm3 = _ret(smh, 3)
        amd1 = _ret(amd, 1)
        tsm1 = _ret(tsm, 1)
        tsm3 = _ret(tsm, 3)
        sk1 = _ret(sk_hynix, 1)
        sam1 = _ret(samsung, 1)
        sk3 = _ret(sk_hynix, 3)
        sam3 = _ret(samsung, 3)
        sg_bond1 = _ret(sg_bond, 1)
        sti1 = _ret(sti, 1)
        dxy1 = _ret(dxy, 1)
        dxy5 = _ret(dxy, 5)
        tips1 = _ret(tips, 1)
        tips5 = _ret(tips, 5)
        tnx1 = _ret(tnx, 1)
        hsi1 = _ret(hsi, 1)
        cnh1 = _ret(cnh, 1)
        kospi1 = _ret(kospi, 1)
        krw1 = _ret(krw, 1)
        twd1 = _ret(twd, 1)
        cop1 = _ret(copper, 1)
        aud1 = _ret(aud, 1)
        vix1 = _ret(vix, 1)

        ai_pulse = (nv1 + sm1) / 2.0
        korea_tech_3d = (sk3 + sam3) / 2.0
        asian_tech_vs_us = ((tsm1 + sk1 + sam1 + amd1) / 4.0) - us1
        semis_vs_nasdaq = sm1 - us1
        lead_semis = (sm3 - us3).clip(lower=0.0)
        lag_semis = (us3 - sm3).clip(lower=0.0)

        tech_up_dxy_down = (us1.clip(lower=0.0)) * (-dxy1.clip(lower=0.0))
        ry1 = -tips1
        real_yield_falling_tech_rising = (-ry1.clip(upper=0.0)) * (us1.clip(lower=0.0))
        vix_spike_tech_pos = (vix1.clip(lower=0.0)) * (us1.clip(lower=0.0))
        high_vol = (vix.rolling(20, min_periods=5).mean() > 20.0).astype(float)

        sgd1 = _ret(sgd, 1)
        foreign_flow = -0.4 * krw1 - 0.3 * twd1 - 0.2 * sgd1 + 0.3 * kospi1

        # VIX term structure / mean reversion
        vix_vix3m_spread = vix - vix3m
        vix_term_slope = vix3m - vix
        vix_contango_flag = np.where(vix9d < vix3m, 1.0, np.where(vix9d > vix3m, -1.0, 0.0))
        vix_depth_of_inversion = (vix9d - vix3m).clip(lower=0.0)

        vix_20d_ma = vix.rolling(20, min_periods=5).mean()
        vix_20d_std = vix.rolling(20, min_periods=5).std()
        vix_60d_ma = vix.rolling(60, min_periods=10).mean()
        vix_60d_std = vix.rolling(60, min_periods=10).std()

        vix_20d_ma_distance_pct = (vix / vix_20d_ma - 1.0) * 100.0
        vix_60d_ma_distance_pct = (vix / vix_60d_ma - 1.0) * 100.0
        vix_zscore_20d = (vix - vix_20d_ma) / vix_20d_std.replace(0, np.nan)
        vix_zscore_60d = (vix - vix_60d_ma) / vix_60d_std.replace(0, np.nan)

        spike_threshold = 26.0
        vix_spike = (vix > spike_threshold).astype(int)
        # Days since last VIX spike (backward-looking)
        days_since_last_vix_spike = vix_spike.groupby((vix_spike != vix_spike.shift()).cumsum()).cumcount()
        days_since_last_vix_spike = days_since_last_vix_spike.where(vix_spike == 0, 0)

        vix_mean_reversion_velocity = (vix.shift(5) - vix) / 5.0
        vvix_5d_ma = vvix.rolling(5, min_periods=1).mean()
        backwardation_rising_vvix = ((vix_term_slope < 0) & (vvix > vvix_5d_ma)).astype(float)

        # Macro surprise proxies
        cesi_us = -tips1
        cesi_us_momentum_1m = -tips1.rolling(20, min_periods=5).mean()
        cesi_us_momentum_3m = -tips1.rolling(60, min_periods=10).mean()
        macro_surprise_flag = (tips1.abs() > 0.15).astype(float)
        cesi_asia = (hsi1 * 0.3 + kospi1 * 0.3)

        # Geopolitical risk proxies
        us_china_tech_tension = 0.3 * dxy1 + 0.3 * cnh1 - 0.2 * asian_tech_vs_us - 0.2 * hsi1
        taiwan_strait_risk = 0.35 * twd1 - 0.3 * tsm1 - 0.2 * asian_tech_vs_us + 0.15 * vix
        korea_risk = 0.4 * krw1 - 0.3 * sk1 - 0.2 * sam1 + 0.1 * vix
        supply_chain_disruption = -0.4 * cop1 + 0.2 * dxy1 + 0.15 * semis_vs_nasdaq + 0.1 * vix
        geopolitical_risk_score = (us_china_tech_tension + taiwan_strait_risk + korea_risk + supply_chain_disruption) / 4.0

        def _ath(s: pd.Series) -> pd.Series:
            return (s / s.rolling(252, min_periods=20).max() - 1.0) * 100.0

        def _rsi_series(s: pd.Series) -> pd.Series:
            return s.rolling(14).apply(lambda x: float(_rsi(pd.Series(x)).iloc[-1]) if len(x) >= 14 else np.nan, raw=True)

        df = pd.DataFrame(
            {
                "us_tech_change_pct": us1,
                "us_tech_overnight_change_pct": us1,
                "us_tech_2d_change_pct": us2,
                "us_tech_3d_change_pct": us3,
                "us_tech_5d_change_pct": us5,
                "sp500_change_pct": sp1,
                "nvda_change_pct": nv1,
                "nvda_3d_change_pct": nv3,
                "smh_change_pct": sm1,
                "smh_3d_change_pct": sm3,
                "amd_change_pct": amd1,
                "ai_infra_pulse": ai_pulse,
                "tsm_change_pct": tsm1,
                "tsm_3d_change_pct": tsm3,
                "sk_hynix_change_pct": sk1,
                "samsung_change_pct": sam1,
                "korea_tech_3d_change_pct": korea_tech_3d,
                "japan_tech_change_pct": sg_bond1,
                "nikkei_change_pct": sti1,
                "usd_krw_change_pct": krw1,
                "dxy_change_pct": dxy1,
                "dxy_5d_change_pct": dxy5,
                "aud_usd_change_pct": aud1,
                "usd_cnh_change_pct": cnh1,
                "usd_twd_change_pct": twd1,
                "usd_sgd_change_pct": sgd1,
                "us_10y_change_pct": tnx1,
                "real_yield_level": tips,
                "real_yield_1d_change_pct": -tips1,
                "real_yield_5d_change_pct": -tips5,
                "vix_level": vix,
                "vix_change_pct": vix1,
                "vix3m": vix3m,
                "vix9d": vix9d,
                "vvix": vvix,
                "vix_vix3m_spread": vix_vix3m_spread,
                "vix_term_slope": vix_term_slope,
                "vix_contango_flag": vix_contango_flag,
                "vix_depth_of_inversion": vix_depth_of_inversion,
                "vix_20d_ma_distance_pct": vix_20d_ma_distance_pct,
                "vix_60d_ma_distance_pct": vix_60d_ma_distance_pct,
                "vix_zscore_20d": vix_zscore_20d,
                "vix_zscore_60d": vix_zscore_60d,
                "days_since_last_vix_spike": days_since_last_vix_spike,
                "vix_mean_reversion_velocity": vix_mean_reversion_velocity,
                "backwardation_rising_vvix": backwardation_rising_vvix,
                "kospi_change_pct": kospi1,
                "hsi_change_pct": hsi1,
                "copper_change_pct": cop1,
                "semis_vs_nasdaq": semis_vs_nasdaq,
                "asian_tech_vs_us": asian_tech_vs_us,
                "semis_3d_lead_nasdaq": lead_semis,
                "semis_3d_lag_nasdaq": lag_semis,
                "tech_up_dxy_down": tech_up_dxy_down,
                "real_yield_falling_tech_rising": real_yield_falling_tech_rising,
                "vix_spike_tech_positive": vix_spike_tech_pos,
                "high_volatility_regime": high_vol,
                "foreign_flow_proxy": foreign_flow,
                "cesi_us": cesi_us,
                "cesi_asia": cesi_asia,
                "cesi_us_momentum_1m": cesi_us_momentum_1m,
                "cesi_us_momentum_3m": cesi_us_momentum_3m,
                "macro_surprise_flag": macro_surprise_flag,
                "us_china_tech_tension": us_china_tech_tension,
                "taiwan_strait_risk": taiwan_strait_risk,
                "korea_risk": korea_risk,
                "supply_chain_disruption": supply_chain_disruption,
                "geopolitical_risk_score": geopolitical_risk_score,
                "news_sentiment_score": 0.0,
                "us_tech_rsi_14": _rsi_series(us_tech),
                "nvda_rsi_14": _rsi_series(nvda),
                "smh_rsi_14": _rsi_series(smh),
                "us_tech_ath_distance_pct": _ath(us_tech),
                "nvda_ath_distance_pct": _ath(nvda),
                "smh_ath_distance_pct": _ath(smh),
            }
        )
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        return df

    def build(self, dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
        df = self.derived
        if dates is not None:
            dates = pd.to_datetime(dates).tz_localize(None).normalize()
            df = df.reindex(dates, method="ffill")
        return df

    def to_feature_vector(self, row: pd.Series, data_as_of: Any = None) -> Any:
        from first_sentier_bridge_predictor.models import FeatureVector

        fields = {f for f in FeatureVector.model_fields if not f.startswith("_")}
        data: dict[str, Any] = {}
        for k in fields:
            val = row.get(k)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                data[k] = val
        data["primary_rule_score"] = 0.0
        data["any_veto"] = False
        if data_as_of is not None:
            data["data_as_of"] = data_as_of
        return FeatureVector(**data)
