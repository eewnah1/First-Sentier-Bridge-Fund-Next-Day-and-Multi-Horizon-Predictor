"""Robust multi-asset data fetchers for the First Sentier Bridge Fund Fund (SGD) predictor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from first_sentier_bridge_predictor.config import Settings, get_settings
from first_sentier_bridge_predictor.logging_config import get_logger
from first_sentier_bridge_predictor.timezone import now_sgt

logger = get_logger(__name__)

# Ticker groups — first available ticker in each list is preferred.
# First Sentier Bridge Fund is ~57% Asia ex-Japan growth/SMID equity,
# ~38% Singapore government bonds / SGD fixed income, with Taiwan/electronics bias.
US_TECH = ["AAXJ", "EWT", "^TWII", "EPHE"]  # Asia ex-Japan SMID/equity lead
SPX = ["^STI", "EWS"]  # Singapore / domestic demand proxy
NVDA = ["EWT"]  # Taiwan tech / electronics lead
SEMIS = ["^TWII", "SMH", "SOXX"]  # Taiwan electronics / semiconductor proxy
AMD = ["EPHE", "EWH", "EWS"]  # Asia SMID / HK / Singapore fallback
TSM = ["EWT", "^TWII"]  # Taiwan SMID electronics
SK_HYNIX = ["EWY", "^KS11"]  # Korea equity
SAMSUNG = ["EWS", "^STI", "EWH"]  # Singapore / Hong Kong equity proxy
JAPAN_TECH = ["A35.SI", "^TNX"]  # Singapore government bonds / global bond proxy
NIKKEI = ["^STI", "EWS"]  # Singapore STI / domestic demand
DXY = ["DX-Y.NYB", "UUP"]
VIX = ["^VIX"]
VIX3M = ["^VIX3M"]
VIX9D = ["^VIX9D"]
VVIX = ["^VVIX"]  # CBOE VVIX (vol-of-vol)
AUD_USD = ["SGD=X", "AUDSGD=X"]  # USD/SGD and AUD/SGD; SGD weakness is a mixed/earnings proxy
US_10Y = ["^TNX"]
REAL_YIELD_PROXIES = ["TIP", "STIP"]
CNH = ["CNH=X"]
HSI = ["^HSI", "FXI", "MCHI"]
KOSPI = ["^KS11", "EWY"]
KRW = ["KRW=X"]
TWD = ["TWD=X"]
COPPER = ["HG=F"]

# US Treasury / macro proxies
TREASURY_2Y = ["^IRX"]
TREASURY_10Y = ["^TNX"]
TREASURY_30Y = ["^TYX"]
GOLD = ["GC=F"]
SILVER = ["SI=F"]

# Major macro surprise indices (best-effort yfinance tickers; many are not free)
CESI_US_PROXIES = ["DBAW", "SPY"]  # proxy placeholders
CESI_ASIA_PROXIES = ["AAXJ", "EWT"]


@dataclass
class FetchResult:
    """Result of a single external data fetch."""

    name: str
    data: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    last_success_at: str | None = None
    value: str | None = None
    error: str | None = None
    ticker: str | None = None


def _sgt_iso() -> str:
    return now_sgt().isoformat()


def _yf_download(tickers: list[str], period: str = "3mo", interval: str = "1d") -> pd.DataFrame:
    """Defensive yfinance download with per-ticker fallback."""
    if not tickers:
        return pd.DataFrame()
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
            raise ValueError("empty dataframe")
        return df
    except Exception:  # noqa: BLE001
        frames: list[pd.DataFrame] = []
        for ticker in tickers:
            try:
                t = yf.Ticker(ticker)
                hist = t.history(period=period, interval=interval, auto_adjust=True)
                if not hist.empty:
                    frames.append(hist[["Close"]].rename(columns={"Close": ticker}))
            except Exception:  # noqa: BLE001
                continue
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, axis=1)


def _extract_close(df: pd.DataFrame, ticker: str) -> pd.Series:
    """Extract a close series from a yfinance multi-ticker frame."""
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


def _latest_change(s: pd.Series) -> float | None:
    if s.empty or len(s) < 2:
        return None
    val = (s.iloc[-1] / s.iloc[-2] - 1.0) * 100.0
    return None if np.isnan(val) else float(val)


def _n_day_change(s: pd.Series, n: int) -> float | None:
    if s.empty or len(s) <= n:
        return None
    val = (s.iloc[-1] / s.iloc[-(n + 1)] - 1.0) * 100.0
    return None if np.isnan(val) else float(val)


def _rsi(s: pd.Series, period: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _ath_distance(s: pd.Series, window: int = 252) -> float | None:
    if s.empty:
        return None
    recent = s.tail(window)
    return (s.iloc[-1] / recent.max() - 1.0) * 100.0


def _volume_ratio(s: pd.Series, window: int = 20) -> float | None:
    if s.empty or len(s) <= window:
        return None
    # volume data may be absent; return 1.0 as neutral when missing.
    return s.iloc[-1] / s.tail(window).mean()


def _fmt(value: float | None, suffix: str = "%") -> str:
    if value is None:
        return "n/a"
    return f"{value:+.2f}{suffix}"


def _first_valid(df: pd.DataFrame, tickers: list[str]) -> pd.Series:
    for t in tickers:
        s = _extract_close(df, t)
        if not s.empty:
            return s
    return pd.Series(dtype=float)


class DataFetcher:
    """Fetch and pre-compute all inputs needed by the feature builder."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def fetch_all(self) -> dict[str, FetchResult]:
        results: dict[str, FetchResult] = {}

        results["us_tech"] = self._fetch_group("us_tech", US_TECH, lambda df: f"AsiaExJapan={_fmt(_latest_change(_first_valid(df, US_TECH)))}")
        results["spx"] = self._fetch_group("spx", SPX, lambda df: f"STI={_fmt(_latest_change(_first_valid(df, SPX)))}")
        results["nvidia_semis"] = self._fetch_group("nvidia_semis", NVDA + SEMIS, self._fmt_semis)
        results["tsm_taiwan"] = self._fetch_group("tsm_taiwan", TSM, lambda df: f"TaiwanSMID={_fmt(_latest_change(_first_valid(df, TSM)))}")
        results["sk_hynix_korea"] = self._fetch_group("sk_hynix_korea", SK_HYNIX, lambda df: f"Korea={_fmt(_latest_change(_first_valid(df, SK_HYNIX)))}")
        results["samsung_korea"] = self._fetch_group("samsung_korea", SAMSUNG, lambda df: f"SingaporeHK={_fmt(_latest_change(_first_valid(df, SAMSUNG)))}")
        results["japan_tech"] = self._fetch_group("japan_tech", JAPAN_TECH, lambda df: f"SGBond={_fmt(_latest_change(_first_valid(df, JAPAN_TECH)))}")
        results["nikkei"] = self._fetch_group("nikkei", NIKKEI, lambda df: f"STI={_fmt(_latest_change(_first_valid(df, NIKKEI)))}")
        results["dxy"] = self._fetch_group("dxy", DXY, lambda df: f"DXY={_fmt(_latest_change(_first_valid(df, DXY)))}")
        results["vix_global_risk"] = self._fetch_group("vix_global_risk", VIX, self._fmt_vix)
        results["aud_usd"] = self._fetch_group("aud_usd", AUD_USD, lambda df: f"USD/SGD={_fmt(_latest_change(_first_valid(df, AUD_USD)))}")
        results["us_10y"] = self._fetch_group("us_10y", US_10Y, lambda df: f"10Y={_fmt(_latest_change(_first_valid(df, US_10Y)), ' bps')}")
        results["real_yields"] = self._fetch_group("real_yields", REAL_YIELD_PROXIES, lambda df: f"RealYieldProxy={_fmt(_latest_change(_first_valid(df, REAL_YIELD_PROXIES)))}")
        results["china_asia"] = self._fetch_group("china_asia", HSI + CNH, self._fmt_china)
        results["kospi"] = self._fetch_group("kospi", KOSPI, lambda df: f"KOSPI={_fmt(_latest_change(_first_valid(df, KOSPI)))}")
        results["foreign_flow"] = self._fetch_group("foreign_flow", KRW + TWD + ["SGD=X"], self._fmt_fx_flows)
        results["copper"] = self._fetch_group("copper", COPPER, lambda df: f"Copper={_fmt(_latest_change(_first_valid(df, COPPER)))}")
        results["vix_term"] = self._fetch_vix_term()
        results["macro"] = self._fetch_macro_proxy()
        results["news"] = self._fetch_news()

        return results

    def _fetch_group(
        self,
        name: str,
        tickers: list[str],
        value_fn,
        period: str = "3mo",
    ) -> FetchResult:
        try:
            df = _yf_download(tickers, period=period)
            if df.empty:
                raise RuntimeError(f"No price data for {name}")
            value = value_fn(df)
            first_ticker = None
            for t in tickers:
                s = _extract_close(df, t)
                if not s.empty:
                    first_ticker = t
                    break
            return FetchResult(
                name=name,
                data={"df": df},
                status="ok",
                last_success_at=_sgt_iso(),
                value=value,
                ticker=first_ticker,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s fetch failed: %s", name, exc)
            return FetchResult(
                name=name,
                status="failed",
                error=str(exc),
                last_success_at=_sgt_iso(),
            )

    def _fmt_semis(self, df: pd.DataFrame) -> str:
        # Taiwan tech / electronics; first valid among configured tickers
        taiwan_tech = _first_valid(df, NVDA + SEMIS)
        parts = []
        if not taiwan_tech.empty:
            parts.append(f"TaiwanTech={_fmt(_latest_change(taiwan_tech))}")
        return "; ".join(parts) if parts else "live"

    def _fmt_vix(self, df: pd.DataFrame) -> str:
        vix = _first_valid(df, VIX)
        if vix.empty:
            return "n/a"
        level = vix.iloc[-1] if not vix.empty else None
        ch = _latest_change(vix)
        return f"VIX={level:.2f} ({_fmt(ch)})" if level is not None and ch is not None else "n/a"

    def _fmt_china(self, df: pd.DataFrame) -> str:
        hsi = _first_valid(df, HSI)
        cnh = _first_valid(df, CNH)
        parts = []
        if not hsi.empty:
            parts.append(f"HSI={_fmt(_latest_change(hsi))}")
        if not cnh.empty:
            parts.append(f"CNH={_fmt(_latest_change(cnh))}")
        return "; ".join(parts) if parts else "n/a"

    def _fmt_fx_flows(self, df: pd.DataFrame) -> str:
        krw = _first_valid(df, KRW)
        twd = _first_valid(df, TWD)
        sgd = _first_valid(df, ["SGD=X"])
        parts = []
        if not krw.empty:
            parts.append(f"KRW={_fmt(_latest_change(krw))}")
        if not twd.empty:
            parts.append(f"TWD={_fmt(_latest_change(twd))}")
        if not sgd.empty:
            parts.append(f"SGD={_fmt(_latest_change(sgd))}")
        return "; ".join(parts) if parts else "n/a"

    def _fetch_vix_term(self) -> FetchResult:
        try:
            df = _yf_download(VIX + VIX3M + VIX9D + VVIX, period="6mo")
            if df.empty:
                raise RuntimeError("no VIX term data")
            vix = _first_valid(df, VIX)
            vix3m = _first_valid(df, VIX3M)
            vix9d = _first_valid(df, VIX9D)
            vvix = _first_valid(df, VVIX)
            parts = []
            for label, s in [("VIX", vix), ("VIX3M", vix3m), ("VIX9D", vix9d), ("VVIX", vvix)]:
                s_clean = s.dropna()
                if not s_clean.empty:
                    parts.append(f"{label}={s_clean.iloc[-1]:.2f}")
            return FetchResult(
                name="vix_term",
                data={"df": df},
                status="ok",
                last_success_at=_sgt_iso(),
                value="; ".join(parts) if parts else "live",
            )
        except Exception as exc:  # noqa: BLE001
            return FetchResult(name="vix_term", status="failed", error=str(exc))

    def _fetch_macro_proxy(self) -> FetchResult:
        """Best-effort macro proxy using FRED if an API key is configured."""
        from first_sentier_bridge_predictor.config import get_settings

        settings = get_settings()
        if not settings.fred_api_key:
            return FetchResult(
                name="macro",
                status="ok",
                value="FRED API key not configured; using yield-derived macro surprise fallback",
                error="FRED API key not configured; macro surprises unavailable",
                last_success_at=_sgt_iso(),
            )
        try:
            import requests

            base = "https://api.stlouisfed.org/fred/series/observations"
            series = {"T10YIE": "10Y breakeven", "T10Y2Y": "10Y-2Y spread"}
            obs: dict[str, str] = {}
            for sid, label in series.items():
                r = requests.get(
                    base,
                    params={"series_id": sid, "api_key": settings.fred_api_key, "file_type": "json", "limit": 1, "sort_order": "desc"},
                    timeout=10,
                )
                if r.status_code == 200:
                    data = r.json().get("observations", [])
                    if data:
                        obs[label] = data[0].get("value", "n/a")
            return FetchResult(name="macro", data={"obs": obs}, status="ok" if obs else "stale", value=str(obs), last_success_at=_sgt_iso())
        except Exception as exc:  # noqa: BLE001
            return FetchResult(name="macro", status="failed", error=str(exc), last_success_at=_sgt_iso())

    def _fetch_news(self) -> FetchResult:
        from first_sentier_bridge_predictor.config import get_settings

        settings = get_settings()
        if not settings.newsapi_api_key:
            return FetchResult(
                name="news",
                status="ok",
                value="NewsAPI key not configured; sentiment disabled",
                error="NewsAPI key not configured; news sentiment unavailable",
                last_success_at=_sgt_iso(),
            )
        try:
            import requests

            r = requests.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": "(Asia economy OR Singapore OR Taiwan OR China OR Korea OR semiconductor OR Fed OR MAS) AND (market OR trade)",
                    "language": "en",
                    "sortBy": "publishedAt",
                    "pageSize": 10,
                    "apiKey": settings.newsapi_api_key,
                },
                timeout=10,
            )
            r.raise_for_status()
            articles = r.json().get("articles", [])
            headlines = [a.get("title", "") for a in articles[:5]]
            return FetchResult(name="news", data={"headlines": headlines}, status="ok", value=f"{len(headlines)} headlines", last_success_at=_sgt_iso())
        except Exception as exc:  # noqa: BLE001
            return FetchResult(name="news", status="failed", error=str(exc), last_success_at=_sgt_iso())
