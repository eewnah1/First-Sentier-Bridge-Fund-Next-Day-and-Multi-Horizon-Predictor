# First Sentier Bridge Fund Multi-Horizon Direction Predictor

A high-conviction, transparent hybrid rule + ML multi-horizon direction predictor for the **First Sentier Bridge Fund (SGD)**.

Fund context: a balanced multi-asset fund investing in the FSSA Asian Equity Plus Fund (Asia Pacific ex-Japan equities, ~50% equity sleeve with Taiwan/China/Korea tech and financials exposure) and the First Sentier Asian Quality Bond Fund (Asian investment-grade government/quasi-government bonds hedged to SGD). Benchmark: 50% MSCI AC Asia Pacific ex Japan Index + 50% J.P. Morgan JACI Investment Grade Index (hedged to S$).

## What it does

- Fetches real-time market data for Asia ex-Japan SMID equity (AAXJ/EWT), Taiwan tech/electronics (EWT/TWII/SMH), Korea (EWY/KOSPI), Singapore/Hong Kong (EWS/EWH/STI), Singapore bonds (A35.SI/TNX), DXY, VIX, USD/SGD & AUD/SGD, real yields, China/Asia proxies and copper.
- Engineers the required features (overnight / multi-day returns, relative strength, Asia tech momentum pulse, DXY/real-yield interactions, VIX regime, RSI / distance-from-high, volatility flags, macro surprise proxies, geopolitical risk score, news sentiment).
- Runs a primary rule-based score with full per-factor transparency.
- Uses per-horizon LightGBM / XGBoost / logistic classifiers to produce 4-class probabilities: **Major Up**, **Mildly Up**, **Mildly Down**, **Major Down**.
- Hard-veto filters temper bullish cases when risk spikes, VIX surges, Korea/Taiwan/Asia SMID crashes, or equity is overbought near highs.
- Backtests against actual 12-month NAV history.
- Exposes a FastAPI backend and a dark-themed dashboard.

## Horizons

- Next Day (Day 1)
- Day 2
- Day 3
- 1 Week (5 trading days)
- 2 Weeks (10 trading days)
- 1 Month (20 trading days)
- 40–60 days

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Train the models and run the backtest:

```bash
python notebooks/unit_price_backtest.py
python main.py
```

The dashboard is served at `http://localhost:8000/`.

## CLI

```bash
first_sentier-predict predict          # live prediction
first_sentier-predict mock-predict     # dry run
first_sentier-predict train --fund-prices notebooks/data/first_sentier_unit_prices.xlsx
first_sentier-predict backtest --fund-prices notebooks/data/first_sentier_unit_prices.xlsx
```

## Docker

```bash
docker compose up --build
```

## Testing

```bash
pytest tests -q
ruff check src tests notebooks
```

## Project structure

```
.
├── src/first_sentier_bridge_predictor/
│   ├── api/            # FastAPI app, routes and dashboard
│   ├── backtest/       # Historical feature builder and backtest
│   ├── config.py       # Settings, horizons, thresholds, weights
│   ├── data/           # Market fetchers with graceful degradation
│   ├── models.py       # Pydantic domain models
│   ├── scoring/        # Rule engine and ML models
│   ├── storage/        # SQLite persistence
│   └── cli.py          # CLI
├── notebooks/
│   ├── data/           # NAV and factsheet
│   └── unit_price_backtest.py
├── main.py
├── pyproject.toml
└── docker/
    └── Dockerfile.api
```

## Data sources and limitations

- Market data is from **Yahoo Finance** via `yfinance`.
- Historical futures / options proxies are best-effort; VIX is the US VIX (no live Asia vol-of-vol data is available without a paid feed).
- Foreign-flow proxies use KRW, TWD, SGD and KOSPI returns rather than official EPFR/KSD deposits.
- The SGD share class moves with the underlying Asia ex-Japan growth/SMID + Singapore bond sleeve; SGD FX is included as a factor.
- The 12-month NAV backtest measures directional accuracy against actual First Sentier Bridge Fund SGD unit prices.

## License

MIT
