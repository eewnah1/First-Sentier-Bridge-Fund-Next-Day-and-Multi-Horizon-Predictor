"""First Sentier Bridge Fund Fund multi-horizon rule-based scoring engine."""

from __future__ import annotations

import math

from first_sentier_bridge_predictor.config import Settings, get_settings
from first_sentier_bridge_predictor.logging_config import get_logger
from first_sentier_bridge_predictor.models import (
    DataQualityFlags,
    Direction,
    FactorContribution,
    FeatureVector,
    FundPrediction,
    HorizonPrediction,
    HorizonProbabilities,
)
from first_sentier_bridge_predictor.scoring.ml import MultiHorizonML
from first_sentier_bridge_predictor.timezone import now_sgt

logger = get_logger(__name__)

BUCKET_SCORES = {
    Direction.MAJOR_UP.value: 95.0,
    Direction.MILDLY_UP.value: 67.5,
    Direction.MILDLY_DOWN.value: 32.5,
    Direction.MAJOR_DOWN.value: 5.0,
}


def _safe(value: float | None, default: float = 0.0) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    return float(value)


def _clamp(value: float | None, low: float, high: float, default: float = 0.0) -> float:
    if value is None or math.isnan(value):
        return default
    return max(low, min(high, value))


def _direction(score: float) -> str:
    if score >= 55:
        return "bullish"
    if score <= 45:
        return "bearish"
    return "neutral"


def _fmt(value: float | None, unit: str = "%") -> str:
    if value is None:
        return "n/a"
    if unit == "%":
        return f"{value:+.2f}%"
    if unit == "level":
        return f"{value:.2f}"
    return f"{value:.2f}"


def _score_return(ret: float | None, bullish_at: float = 1.0, bearish_at: float = -1.0) -> float:
    """Map a percent return to a 0-100 bullish score using a soft tanh."""
    if ret is None:
        return 50.0
    if bullish_at == bearish_at:
        return 50.0
    k = 0.5493061443340549
    if ret >= 0:
        scale = bullish_at / k if bullish_at != 0 else 1.0
        return _clamp(50.0 + 50.0 * math.tanh(ret / scale), 0.0, 100.0)
    scale = -bearish_at / k if bearish_at != 0 else 1.0
    return _clamp(50.0 - 50.0 * math.tanh(-ret / scale), 0.0, 100.0)


def _bucket_for_score(score: float, settings: Settings) -> Direction:
    major_up = settings.bucket_threshold_major_up
    major_down = settings.bucket_threshold_major_down
    mildly_up = settings.bucket_threshold_mildly_up
    mildly_down = settings.bucket_threshold_mildly_down
    neutral_mid = (mildly_up + mildly_down) / 2.0

    if score >= major_up:
        return Direction.MAJOR_UP
    if score >= mildly_up:
        return Direction.MILDLY_UP
    if score >= neutral_mid:
        return Direction.MILDLY_UP
    if score >= mildly_down:
        return Direction.MILDLY_DOWN
    if score >= major_down:
        return Direction.MILDLY_DOWN
    return Direction.MAJOR_DOWN


def _bucket_from_probs(probs: HorizonProbabilities, settings: Settings) -> Direction:
    """Bucket with highest probability, with thresholds as tiebreakers."""
    mapping = {
        Direction.MAJOR_UP.value: probs.major_up,
        Direction.MILDLY_UP.value: probs.mildly_up,
        Direction.MILDLY_DOWN.value: probs.mildly_down,
        Direction.MAJOR_DOWN.value: probs.major_down,
    }
    best = max(mapping, key=lambda k: (mapping[k], BUCKET_SCORES[k]))
    return Direction(best)


class ScoringEngine:
    """Compute multi-horizon directional scores for the First Sentier Bridge Fund Fund (SGD)."""

    def __init__(self, settings: Settings | None = None, ml: MultiHorizonML | None = None):
        self.settings = settings or get_settings()
        self.ml = ml if ml is not None else MultiHorizonML(self.settings)

    # ------------------------------------------------------------------
    # Factor scorers
    # ------------------------------------------------------------------

    def _score_us_tech_lead(self, fv: FeatureVector) -> FactorContribution:
        t1 = _safe(fv.us_tech_change_pct)
        t3 = _safe(fv.us_tech_3d_change_pct)
        t5 = _safe(fv.us_tech_5d_change_pct)
        lead = 0.55 * t1 + 0.25 * t3 + 0.20 * t5
        score = _score_return(lead, bullish_at=1.2, bearish_at=-1.2)
        return FactorContribution(
            name="Asia ex-Japan SMID Equity Lead",
            raw_value=t1,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_us_tech_lead,
            score=score,
            note=f"Asia ex-Japan SMID proxy (AAXJ/EWT) 1d {_fmt(t1)}, 3d {_fmt(t3)}, 5d {_fmt(t5)}.",
            group="Primary",
        )

    def _score_nvidia_semis(self, fv: FeatureVector) -> FactorContribution:
        nv = _safe(fv.nvda_change_pct)
        sm = _safe(fv.smh_change_pct)
        amd = _safe(fv.amd_change_pct)
        lead = 0.50 * nv + 0.30 * sm + 0.20 * amd
        score = _score_return(lead, bullish_at=1.6, bearish_at=-1.6)
        return FactorContribution(
            name="Taiwan Tech / Electronics (EWT/TWII/SMH)",
            raw_value=nv,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_nvidia_semis,
            score=score,
            note=f"Taiwan tech lead {_fmt(nv)}, Taiwan electronics {_fmt(sm)}, Asia SMID fallback {_fmt(amd)}.",
            group="Primary",
        )

    def _score_ai_infra(self, fv: FeatureVector) -> FactorContribution:
        pulse = _safe(fv.ai_infra_pulse)
        nv3 = _safe(fv.nvda_3d_change_pct)
        lead = 0.6 * pulse + 0.4 * nv3
        score = _score_return(lead, bullish_at=1.6, bearish_at=-1.6)
        return FactorContribution(
            name="Taiwan / Asia Tech Momentum Pulse",
            raw_value=pulse,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_ai_infra,
            score=score,
            note=f"Taiwan tech average 1d {_fmt(pulse)}, 3d {_fmt(nv3)}.",
            group="Primary",
        )

    def _score_tsm_taiwan(self, fv: FeatureVector) -> FactorContribution:
        t = _safe(fv.tsm_change_pct)
        t3 = _safe(fv.tsm_3d_change_pct)
        lead = 0.65 * t + 0.35 * t3
        score = _score_return(lead, bullish_at=1.4, bearish_at=-1.4)
        return FactorContribution(
            name="Taiwan SMID Electronics (EWT/TWII)",
            raw_value=t,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_tsm_taiwan,
            score=score,
            note=f"Taiwan SMID/electronics 1d {_fmt(t)}, 3d {_fmt(t3)}.",
            group="Primary",
        )

    def _score_sk_hynix_korea(self, fv: FeatureVector) -> FactorContribution:
        sk = _safe(fv.sk_hynix_change_pct)
        sam = _safe(fv.samsung_change_pct)
        k3 = _safe(fv.korea_tech_3d_change_pct)
        lead = 0.40 * sk + 0.30 * sam + 0.30 * k3
        score = _score_return(lead, bullish_at=1.6, bearish_at=-1.6)
        return FactorContribution(
            name="Korea + Singapore/HK Equity",
            raw_value=sk,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_sk_hynix_korea,
            score=score,
            note=f"Korea {_fmt(sk)}, Singapore/HK {_fmt(sam)}, blended 3d {_fmt(k3)}.",
            group="Primary",
        )

    def _score_japan_tech(self, fv: FeatureVector) -> FactorContribution:
        j = _safe(fv.japan_tech_change_pct)
        n = _safe(fv.nikkei_change_pct)
        lead = 0.60 * j + 0.40 * n
        score = _score_return(lead, bullish_at=0.6, bearish_at=-0.6)
        return FactorContribution(
            name="Singapore Government Bonds / SGD Fixed Income",
            raw_value=j,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_japan_tech,
            score=score,
            note=f"SG bond proxy (A35.SI/TNX) 1d {_fmt(j)}, Singapore STI {_fmt(n)}; bond prices rising is bullish for the fixed-income sleeve.",
            group="Primary",
        )

    def _score_dxy(self, fv: FeatureVector) -> FactorContribution:
        ch = _safe(fv.dxy_change_pct)
        ch5 = _safe(fv.dxy_5d_change_pct)
        lead = -1.0 * (0.75 * ch + 0.25 * ch5)
        score = _score_return(lead, bullish_at=0.5, bearish_at=-0.5)
        return FactorContribution(
            name="USD / DXY strength",
            raw_value=ch,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_dxy,
            score=score,
            note=f"DXY 1d {_fmt(ch)}, 5d {_fmt(ch5)}; a weaker USD is bullish for Asia EM / SGD assets.",
            group="Primary",
        )

    def _score_vix_global_risk(self, fv: FeatureVector) -> FactorContribution:
        vix = _safe(fv.vix_level)
        vix_ch = _safe(fv.vix_change_pct)
        base = _score_return(-vix_ch, bullish_at=2.0, bearish_at=-2.0)
        penalty = 0.0
        if vix > 26:
            penalty = min(25.0, (vix - 26.0) * 2.5)
        elif vix > 20:
            penalty = (vix - 20.0) * 1.0
        score = _clamp(base - penalty, 0.0, 100.0)
        return FactorContribution(
            name="VIX / Global Risk Sentiment",
            raw_value=vix,
            raw_unit="level",
            direction=_direction(score),
            weight=self.settings.weight_vix_global_risk,
            score=score,
            note=f"VIX level {vix:.2f}, 1d change {_fmt(vix_ch)}; falling/low VIX is bullish.",
            group="Primary",
        )

    def _score_aud_usd(self, fv: FeatureVector) -> FactorContribution:
        aud = _safe(fv.aud_usd_change_pct)
        score = _score_return(aud, bullish_at=0.4, bearish_at=-0.4)
        return FactorContribution(
            name="USD/SGD & AUD/SGD",
            raw_value=aud,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_aud_usd,
            score=score,
            note=f"USD/SGD 1d {_fmt(aud)}; SGD strength/Asia FX stability supports the SGD share class.",
            group="Secondary",
        )

    def _score_us_10y(self, fv: FeatureVector) -> FactorContribution:
        tnx = _safe(fv.us_10y_change_pct)
        lead = -1.0 * tnx
        score = _score_return(lead, bullish_at=0.10, bearish_at=-0.10)
        return FactorContribution(
            name="Global / Singapore Bond Yields",
            raw_value=tnx,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_us_10y,
            score=score,
            note=f"10Y yield change {_fmt(tnx)}; falling yields support both equity valuations and bond prices.",
            group="Primary",
        )

    def _score_china_asia(self, fv: FeatureVector) -> FactorContribution:
        hsi = _safe(fv.hsi_change_pct)
        cnh = _safe(fv.usd_cnh_change_pct)
        # Weaker CNH (positive usd_cnh_change_pct) is a headwind.
        lead = 0.7 * hsi - 0.3 * cnh
        score = _score_return(lead, bullish_at=1.2, bearish_at=-1.2)
        return FactorContribution(
            name="China / Hong Kong Risk Sentiment",
            raw_value=hsi,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_china_asia,
            score=score,
            note=f"Hang Seng/China proxy {_fmt(hsi)}, USD/CNH {_fmt(cnh)}; stable China is bullish for regional risk appetite.",
            group="Secondary",
        )

    def _score_technical_momentum(self, fv: FeatureVector) -> FactorContribution:
        rsi_t = _safe(fv.us_tech_rsi_14)
        rsi_n = _safe(fv.nvda_rsi_14)
        dist_t = _safe(fv.us_tech_ath_distance_pct)
        dist_n = _safe(fv.nvda_ath_distance_pct)

        rsi_bias = (rsi_t - 50.0) * 0.5 + (rsi_n - 50.0) * 0.5
        score = _clamp(50.0 + rsi_bias, 0.0, 100.0)

        if rsi_t > 72.0 and dist_t > -0.5 and (fv.us_tech_change_pct or 0.0) < 0:
            score = _clamp(score - 18.0, 0.0, 100.0)
        elif rsi_t < 30.0 and dist_t < -8.0:
            score = _clamp(score + 12.0, 0.0, 100.0)

        return FactorContribution(
            name="Technical Positioning & Exhaustion",
            raw_value=rsi_t,
            raw_unit="RSI(14)",
            direction=_direction(score),
            weight=self.settings.weight_technical_momentum,
            score=score,
            note=(
                f"Asia ex-Japan RSI {rsi_t:.1f}, Taiwan tech RSI {rsi_n:.1f}; "
                f"distance from recent high Asia {dist_t:.2f}%, Taiwan {dist_n:.2f}%."
            ),
            group="Secondary",
        )

    def _score_fund_momentum(self, fv: FeatureVector) -> FactorContribution:
        r1 = _safe(fv.fund_1d_return_pct)
        r3 = _safe(fv.fund_3d_return_pct)
        r5 = _safe(fv.fund_5d_return_pct)
        lead = 0.5 * r1 + 0.3 * r3 + 0.2 * r5
        score = _score_return(lead, bullish_at=0.8, bearish_at=-0.8)
        return FactorContribution(
            name="Fund Momentum",
            raw_value=r1,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_fund_momentum,
            score=score,
            note=f"Fund 1d {_fmt(r1)}, 3d {_fmt(r3)}, 5d {_fmt(r5)}; short-term momentum of the SGD NAV.",
            group="Secondary",
        )

    def _score_foreign_flow(self, fv: FeatureVector) -> FactorContribution:
        flow = _safe(fv.foreign_flow_proxy)
        score = _score_return(flow, bullish_at=0.8, bearish_at=-0.8)
        return FactorContribution(
            name="Asian FX Flow Proxy",
            raw_value=flow,
            raw_unit="index",
            direction=_direction(score),
            weight=self.settings.weight_foreign_flow,
            score=score,
            note=f"KRW/TWD/SGD + KOSPI flow proxy {flow:+.2f}; Asian FX strength/improving inflows are bullish.",
            group="Secondary",
        )

    def _score_asian_tech_vs_us(self, fv: FeatureVector) -> FactorContribution:
        rel = _safe(fv.asian_tech_vs_us)
        score = _score_return(rel, bullish_at=1.0, bearish_at=-1.0)
        return FactorContribution(
            name="Asian Tech vs US Tech Relative Strength",
            raw_value=rel,
            raw_unit="%",
            direction=_direction(score),
            weight=self.settings.weight_asian_tech_vs_us,
            score=score,
            note=f"Taiwan/Korea/Singapore tech vs US tech relative performance {_fmt(rel)}.",
            group="Secondary",
        )

    def _score_macro_surprise(self, fv: FeatureVector) -> FactorContribution:
        cesi = _safe(fv.cesi_us)
        asia = _safe(fv.cesi_asia)
        mom = _safe(fv.cesi_us_momentum_1m)
        lead = 0.4 * cesi + 0.3 * mom + 0.3 * asia
        score = _score_return(lead, bullish_at=0.25, bearish_at=-0.25)
        return FactorContribution(
            name="Macro Surprise Indices",
            raw_value=cesi,
            raw_unit="index",
            direction=_direction(score),
            weight=self.settings.weight_macro_surprise,
            score=score,
            note=f"US macro surprise {cesi:+.2f}, Asia {asia:+.2f}, 1m momentum {mom:+.2f}.",
            group="Macro",
        )

    def _score_vix_term_structure(self, fv: FeatureVector) -> FactorContribution:
        slope = _safe(fv.vix_term_slope)
        depth = _safe(fv.vix_depth_of_inversion)
        if slope is not None and slope < 0:
            score = _clamp(50.0 - 20.0 * depth - 30.0 * abs(slope), 0.0, 100.0)
        else:
            score = _clamp(50.0 + 20.0 * slope, 0.0, 100.0)
        note = f"VIX term slope {slope:+.2f}, inversion depth {depth:.2f}."
        if fv.vix_contango_flag == -1.0:
            note += " Curve inverted (backwardation)."
        return FactorContribution(
            name="VIX Futures Curve / Roll",
            raw_value=slope,
            raw_unit="spread",
            direction=_direction(score),
            weight=self.settings.weight_vix_term_structure,
            score=score,
            note=note,
            group="VIX",
        )

    def _score_vix_mean_reversion(self, fv: FeatureVector) -> FactorContribution:
        z20 = _safe(fv.vix_zscore_20d)
        z60 = _safe(fv.vix_zscore_60d)
        velocity = _safe(fv.vix_mean_reversion_velocity)
        score = 50.0
        if z20 > 1.5:
            score = _clamp(50.0 + 10.0 * velocity - 15.0 * (z20 - 1.5), 0.0, 100.0)
        elif z20 < -1.0:
            score = _clamp(50.0 - 15.0 * (z20 + 1.0), 0.0, 100.0)
        return FactorContribution(
            name="VIX Mean Reversion",
            raw_value=z20,
            raw_unit="z-score",
            direction=_direction(score),
            weight=self.settings.weight_vix_mean_reversion,
            score=score,
            note=f"VIX z20 {z20:.2f}, z60 {z60:.2f}, mean-rev velocity {velocity:.2f}.",
            group="VIX",
        )

    def _score_geopolitical_risk(self, fv: FeatureVector) -> FactorContribution:
        score = _safe(fv.geopolitical_risk_score)
        # Higher risk lowers bullish score; mildly penalise if > 0.5
        adj = _clamp(50.0 - 15.0 * max(0.0, score - 0.5), 0.0, 100.0)
        level = fv.geopolitical_risk_level or "Low"
        return FactorContribution(
            name="Geopolitical Risk Premium",
            raw_value=score,
            raw_unit="score",
            direction=_direction(adj),
            weight=self.settings.weight_geopolitical_risk,
            score=adj,
            note=f"Geopolitical risk level: {level} (score {score:.2f}).",
            group="Geopolitical",
        )

    def _score_news_sentiment(self, fv: FeatureVector) -> FactorContribution:
        sent = _safe(fv.news_sentiment_score)
        score = _score_return(sent * 10.0, bullish_at=2.0, bearish_at=-2.0)
        return FactorContribution(
            name="News Sentiment",
            raw_value=sent,
            raw_unit="score",
            direction=_direction(score),
            weight=self.settings.weight_news_sentiment,
            score=score,
            note=f"Asia/growth/trade news sentiment {sent:+.2f}.",
            group="Sentiment",
        )

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------

    def _factor_contributions(self, fv: FeatureVector) -> list[FactorContribution]:
        return [
            self._score_us_tech_lead(fv),
            self._score_nvidia_semis(fv),
            self._score_ai_infra(fv),
            self._score_tsm_taiwan(fv),
            self._score_sk_hynix_korea(fv),
            self._score_japan_tech(fv),
            self._score_dxy(fv),
            self._score_vix_global_risk(fv),
            self._score_vix_term_structure(fv),
            self._score_vix_mean_reversion(fv),
            self._score_aud_usd(fv),
            self._score_us_10y(fv),
            self._score_china_asia(fv),
            self._score_technical_momentum(fv),
            self._score_fund_momentum(fv),
            self._score_foreign_flow(fv),
            self._score_asian_tech_vs_us(fv),
            self._score_macro_surprise(fv),
            self._score_geopolitical_risk(fv),
            self._score_news_sentiment(fv),
        ]

    def _primary_score(self, factors: list[FactorContribution]) -> float:
        total_weight = sum(f.weight for f in factors)
        if total_weight == 0:
            return 50.0
        weighted = sum(f.weight * f.score for f in factors)
        return _clamp(weighted / total_weight, 0.0, 100.0)

    def _hard_vetoes(self, fv: FeatureVector) -> list[str]:
        vetoes = []
        vix_level = _safe(fv.vix_level)
        vix_ch = _safe(fv.vix_change_pct)
        if vix_level > self.settings.veto_vix_level and vix_ch > self.settings.veto_vix_change_pct:
            vetoes.append("VIX spiking above 26 and rising")

        nas = _safe(fv.us_tech_change_pct)
        sm = _safe(fv.smh_change_pct)
        if nas < self.settings.veto_nasdaq_drop_pct and sm < self.settings.veto_semis_drop_pct:
            vetoes.append("Asia ex-Japan equity sharply down + Taiwan tech weakness")

        dxy = _safe(fv.dxy_change_pct)
        if dxy > self.settings.veto_dxy_rally_pct and nas < 0:
            vetoes.append("DXY rally pressuring tech")

        sk = _safe(fv.sk_hynix_change_pct)
        sam = _safe(fv.samsung_change_pct)
        krw = _safe(fv.usd_krw_change_pct)
        if sk < self.settings.veto_korea_drop_pct and sam < self.settings.veto_korea_drop_pct and krw > self.settings.veto_krw_rally_pct:
            vetoes.append("Sharp Korea/Singapore selling + KRW weakness")

        rsi = _safe(fv.us_tech_rsi_14)
        dist = _safe(fv.us_tech_ath_distance_pct)
        if rsi > self.settings.veto_rsi_high and dist > self.settings.veto_ath_distance_pct and nas < 0:
            vetoes.append("Asia equity overbought exhaustion near highs")

        if self.settings.veto_tech_drop_vix_spike and vix_level > 24 and vix_ch > 1.5 and nas < -1.0:
            vetoes.append("VIX spike with Asia equity selling")

        if _safe(fv.backwardation_rising_vvix) == 1.0 and vix_level > 22:
            vetoes.append("Backwardation + rising VVIX warns of sustained vol")

        return vetoes

    # ------------------------------------------------------------------
    # Horizons
    # ------------------------------------------------------------------

    def _bucket_returns(self, horizon: int) -> list[float]:
        th = self.settings.bucket_return_thresholds.get(horizon, [2.0, 0.7, -0.7, -2.0])
        major_up = th[0] * 1.0
        mildly_up = (th[0] + th[1]) / 2.0
        mildly_down = (th[2] + th[3]) / 2.0
        major_down = th[3] * 1.0
        return [major_up, mildly_up, mildly_down, major_down]

    def _expected_return(self, probs: HorizonProbabilities, horizon: int) -> float:
        reps = self._bucket_returns(horizon)
        return (
            probs.major_up * reps[0]
            + probs.mildly_up * reps[1]
            + probs.mildly_down * reps[2]
            + probs.major_down * reps[3]
        )

    def _prob_score(self, probs: HorizonProbabilities) -> float:
        return (
            probs.major_up * BUCKET_SCORES[Direction.MAJOR_UP.value]
            + probs.mildly_up * BUCKET_SCORES[Direction.MILDLY_UP.value]
            + probs.mildly_down * BUCKET_SCORES[Direction.MILDLY_DOWN.value]
            + probs.major_down * BUCKET_SCORES[Direction.MAJOR_DOWN.value]
        )

    def _hybrid_bucket_and_confidence(
        self,
        primary_score: float,
        primary_bucket: Direction,
        probs: HorizonProbabilities,
    ) -> tuple[Direction, float]:
        ml_bucket = _bucket_from_probs(probs, self.settings)
        ml_max = max(probs.major_up, probs.mildly_up, probs.mildly_down, probs.major_down)
        ml_score = self._prob_score(probs)

        if primary_bucket == ml_bucket:
            hybrid = primary_bucket
        elif ml_max >= self.settings.ml_override_threshold:
            # When the per-horizon ML model is confident, prefer its bucket.
            hybrid = ml_bucket
        else:
            blended = 0.6 * primary_score + 0.4 * ml_score
            hybrid = _bucket_for_score(blended, self.settings)

        if primary_bucket == hybrid or hybrid == ml_bucket:
            confidence = _clamp(0.55 + ml_max * 0.45, 0.0, 1.0)
        else:
            confidence = _clamp(ml_max * 0.6, 0.0, 1.0)

        return hybrid, confidence

    def _overall_confidence(
        self,
        base_confidence: float,
        lower: float | None,
        upper: float | None,
        horizon: int,
        fv: FeatureVector,
    ) -> float:
        """Combine classifier confidence with interval width and risk penalties."""
        reps = self._bucket_returns(horizon)
        bucket_range = max(1.0, abs(reps[0] - reps[3]))
        width = 0.0
        if lower is not None and upper is not None:
            width = abs(upper - lower)
        width_ratio = min(1.0, width / bucket_range)
        interval_conf = 1.0 - width_ratio

        risk_penalty = 0.0
        if _safe(fv.backwardation_rising_vvix) == 1.0:
            risk_penalty += 0.15
        if _safe(fv.high_volatility_regime) == 1.0:
            risk_penalty += 0.10
        if _safe(fv.geopolitical_risk_score) > 1.5:
            risk_penalty += min(0.15, (fv.geopolitical_risk_score - 1.5) * 0.05)

        return _clamp(base_confidence * max(0.25, interval_conf - risk_penalty) * 100.0, 0.0, 95.0)

    def _quantile_confidence_interval(
        self,
        fv: FeatureVector,
        horizon: int,
        probs: HorizonProbabilities,
    ) -> tuple[float, float, float, float, float]:
        """Return (q10, q50, q90, lower, upper) for a horizon, applying regime-dependent widening."""
        raw = self.ml.predict_quantiles(fv, horizon)
        q10 = _safe(raw.get("lower"))
        q50 = _safe(raw.get("median"))
        q90 = _safe(raw.get("upper"))

        # If quantiles cross, sort them.
        values = sorted([q10, q50, q90])
        q10, q50, q90 = values[0], values[1], values[2]

        # Risk widening: backwardation/rising VVIX and geopolitical risk widen CIs
        widen = 0.0
        if _safe(fv.backwardation_rising_vvix) == 1.0:
            widen += 0.10
        if _safe(fv.high_volatility_regime) == 1.0:
            widen += 0.05
        if _safe(fv.geopolitical_risk_score) > 1.5:
            widen += min(0.10, (fv.geopolitical_risk_score - 1.5) * 0.03)
        if _safe(fv.macro_surprise_flag) == 1.0:
            widen += 0.03

        lower = q10 - abs(q10) * widen
        upper = q90 + abs(q90) * widen
        # Shift toward ML expected return to keep median coherent if quantiles missing
        if abs(q50) < 0.01:
            q50 = self._expected_return(probs, horizon)
        q10, q50, q90 = sorted([q10, q50, q90])
        lower, upper = sorted([lower, upper])
        return round(q10, 3), round(q50, 3), round(q90, 3), round(lower, 3), round(upper, 3)

    def predict(
        self,
        fv: FeatureVector,
        flags: DataQualityFlags | None = None,
    ) -> FundPrediction:
        """Produce a complete FundPrediction for all configured horizons."""
        flags = flags or DataQualityFlags()
        factors = self._factor_contributions(fv)
        primary_score = self._primary_score(factors)
        fv.primary_rule_score = primary_score

        vetoes = self._hard_vetoes(fv)
        fv.any_veto = bool(vetoes)

        primary_bucket = _bucket_for_score(primary_score, self.settings)
        if flags.degraded and primary_bucket in (Direction.MAJOR_UP, Direction.MAJOR_DOWN):
            primary_bucket = Direction.MILDLY_UP if primary_bucket == Direction.MAJOR_UP else Direction.MILDLY_DOWN

        horizons = self.settings.horizons
        names = self.settings.horizon_names

        try:
            ml_available = self.ml.is_available()
            ml_out = self.ml.predict(fv, horizons)
            ml_fallback_reason = None
            ml_bucket = {h: _bucket_from_probs(ml_out[h], self.settings) for h in horizons}
        except Exception as exc:  # noqa: BLE001
            logger.exception("ML prediction failed")
            ml_out = {h: HorizonProbabilities() for h in horizons}
            ml_available = False
            ml_fallback_reason = str(exc)
            ml_bucket = dict.fromkeys(horizons, primary_bucket)

        horizon_predictions: list[HorizonPrediction] = []
        for h in horizons:
            probs = ml_out[h]
            hybrid, conf = self._hybrid_bucket_and_confidence(
                primary_score, primary_bucket, probs
            )
            q10, q50, q90, lower, upper = self._quantile_confidence_interval(fv, h, probs)

            if vetoes and hybrid in (Direction.MAJOR_UP, Direction.MILDLY_UP):
                hybrid = Direction.MILDLY_UP
                conf = _clamp(conf * 0.7, 0.0, 1.0)
                upper = upper * 0.9

            overall_conf = self._overall_confidence(conf, lower, upper, h, fv)

            horizon_predictions.append(
                HorizonPrediction(
                    horizon_name=names.get(h, f"{h}d"),
                    horizon_days=h,
                    primary_bucket=primary_bucket.value,
                    primary_score=round(primary_score, 2),
                    ml_probabilities=probs,
                    ml_bucket=ml_bucket[h].value,
                    hybrid_bucket=hybrid.value,
                    confidence=round(conf, 3),
                    expected_return_pct=round(q50, 3),
                    quantile_10_pct=q10,
                    quantile_50_pct=q50,
                    quantile_90_pct=q90,
                    confidence_interval_lower_pct=lower,
                    confidence_interval_upper_pct=upper,
                    overall_confidence=round(overall_conf, 1),
                    notes=[f"Expected return ~{q50:.2f}% (80% CI [{lower:.2f}%, {upper:.2f}%])"]
                    if not vetoes
                    else [f"Active veto(s); bullish case tempered: {', '.join(vetoes)}"],
                )
            )

        degraded_sources = [name for name, status in flags.model_dump().items() if status in ("stale", "failed")]

        vix_regime = "Contango"
        if _safe(fv.vix_term_slope) < 0:
            vix_regime = "Backwardation"
        elif _safe(fv.vix_term_slope) == 0:
            vix_regime = "Flat"

        return FundPrediction(
            prediction_for_date=now_sgt(),
            data_as_of=fv.data_as_of or now_sgt(),
            features=fv,
            primary_rule_score=round(primary_score, 2),
            factor_contributions=factors,
            horizon_predictions=horizon_predictions,
            data_quality_flags=flags,
            source_status=fv.source_status,
            errors=fv.errors,
            degraded=flags.degraded,
            degraded_sources=degraded_sources,
            hard_vetoes=vetoes,
            macro_surprise_summary={
                "cesi_us": fv.cesi_us,
                "cesi_asia": fv.cesi_asia,
                "macro_surprise_flag": fv.macro_surprise_flag,
                "real_yield_1d_change_pct": fv.real_yield_1d_change_pct,
            },
            vix_regime_summary={
                "vix_level": fv.vix_level,
                "vix3m": fv.vix3m,
                "vix9d": fv.vix9d,
                "vvix": fv.vvix,
                "regime": vix_regime,
                "term_slope": fv.vix_term_slope,
                "depth_of_inversion": fv.vix_depth_of_inversion,
                "backwardation_rising_vvix": fv.backwardation_rising_vvix,
                "vix_zscore_20d": fv.vix_zscore_20d,
                "days_since_last_vix_spike": fv.days_since_last_vix_spike,
            },
            geopolitical_risk_summary={
                "level": fv.geopolitical_risk_level,
                "score": fv.geopolitical_risk_score,
                "us_china_tech_tension": fv.us_china_tech_tension,
                "taiwan_strait_risk": fv.taiwan_strait_risk,
                "korea_risk": fv.korea_risk,
                "supply_chain_disruption": fv.supply_chain_disruption,
            },
            key_headlines=fv.key_headlines or [],
            ml_available=ml_available,
            ml_fallback_reason=ml_fallback_reason,
        )
