# Nifty-Quant

[![Python 3.14+](https://img.shields.io/badge/Python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A systematic, **multi-strategy** backtesting framework for the NSE NIFTY 50 universe, built in Python. Strategies are plug-in modules selected at runtime via Hydra config or the web UI — no code changes required to switch between them.

---

## Features

- **Strategy Plugin System** — each strategy lives in its own file; swap with a single CLI flag or dropdown selector.
- **Survivorship Bias-Free Dynamic Universe** — tracks official semi-annual NSE reconstitutions and corporate actions (2019–2026). On each rebalance date, evaluates and trades only stocks that were genuine index constituents on that date, and triggers immediate exit when a held stock leaves the index or delists.
- **Research-Grade Simulation Accounting** — dynamically sizes pre-evaluation warmup windows and excludes warmup bars from returns/metrics; models true **share-drifting weights** between rebalances with drift-inclusive turnover and NAV-scaled costs; supports both **Close (`T`)** and **Next Open (`T+1`)** execution using split/dividend-adjusted OHLCV.
- **Data Coverage & Integrity Audit** — every run emits a `DataAudit` summary reporting loaded vs. expected constituents, missing/delisted symbols, bounded interior stale-price fills, execution timing, and explicit warnings if `start_date` precedes the verified March 2019 reconstitution timeline.
- **Calibrated Risk Metrics** — wires `conf/metrics/standard.yaml` (`Rf = 6.50%`, 252 trading days), target semi-deviation Sortino ratio, and annualized one-way turnover consistently across CLI, dashboard, and `benchmark.py`.
- **Low-Volatility Anomaly** — ranks universe constituents by trailing realized volatility and weights top-K lowest-risk stocks.
- **Momentum 12-1** — classic cross-sectional momentum with inverse-vol sizing and recent-month skip.
- **AR(p) / ARIMA Signal** — vectorised autoregressive return forecast (batched numpy OLS, ~23,000× faster than MLE) with configurable multi-step `forecast_horizon`.
- **Corporate-Action-Safe Interval Data Cache** — stores full OHLCV per symbol, uses inclusive date boundaries, checks overlapping stitch anchors to auto-refresh full symbol history on retroactive split/dividend restatements, and avoids freezing incomplete intraday `date.today()` bars.
- **Async Compute & Job Queue** — background thread execution (`JobManager`) decoupled from web request loops, with thread-safe Hydra config composition.
- **Real-Time Progress Streaming** — WebSockets (`/ws/backtest/{job_id}`) and REST API (`/api/backtest/...`) stream live backtest progress bars & status updates.
- **Inverse Volatility Sizing** — positions balanced by 60-day rolling σ, strictly capped at `max_weight` per stock with NaN-safe covariance volatility targeting.
- **Realistic Cost Modelling** — brokerage + slippage applied on actual current portfolio NAV and drifted rebalance turnover.
- **Hydra Configuration** — every parameter (strategy, universe, dates, execution timing, risk-free rate, capital, costs) overrideable from CLI or web UI.
- **Web Dashboard** — FastAPI + Jinja2 + WebSocket interface with dynamic strategy selectors, Phase 1 research controls, live data audit diagnostics, and XSS-safe DOM rendering.

---

## Backtest Results (Jan 2022 – Dec 2026)

All strategy runs below use the exact same warmup-free evaluation window (**2022-01-03 → 2026-12-23**, 1,229 trading days), share-drifting portfolio accounting, NAV-scaled brokerage (3 bps) + slippage (5 bps), `Rf = 6.50%`, and 252 trading days/year:

| Metric | Momentum 12-1 (Close) | Momentum 12-1 (Next Open) | Low Volatility (Close) | Low Volatility (Next Open) | AR(2) OLS (1d) | AR(2) OLS (21d) | NIFTY 50 (`^NSEI`, PR) | `NIFTYBEES.NS` (TRI proxy) |
|---|---|---|---|---|---|---|---|---|
| Total return | **+46.93%** | +36.37% | +39.43% | +39.16% | +17.08% | +22.32% | +44.82% | +52.25% |
| Annual return (252d) | **+8.21%** | +6.57% | +7.05% | +7.01% | +3.29% | +4.22% | +7.90% | +9.03% |
| Annual volatility | 10.85% | 10.84% | 10.40% | **10.30%** | 10.90% | 10.41% | 13.82% | 12.62% |
| Downside vol (MAR=`Rf`) | 8.05% | 8.05% | 7.49% | **7.45%** | 8.14% | 7.51% | 9.91% | 8.93% |
| Sharpe ratio (`Rf = 6.5%`) | **0.18** | 0.04 | 0.08 | 0.08 | −0.25 | −0.18 | 0.15 | 0.23 |
| Sortino ratio | **0.25** | 0.06 | 0.11 | 0.11 | −0.33 | −0.24 | 0.21 | 0.33 |
| Max drawdown | **−17.62%** | −22.13% | −21.49% | −23.27% | −23.73% | −20.82% | −16.47% | −15.73% |
| Calmar ratio | **0.47** | 0.30 | 0.33 | 0.30 | 0.14 | 0.20 | 0.48 | 0.57 |
| Turnover (p.a., 1-way) | 264.36% | 245.61% | 183.16% | **182.21%** | 655.87% | 473.14% | — | — |
| Observations | 1,229 days | 1,229 days | 1,229 days | 1,229 days | 1,229 days | 1,229 days | 1,227 days | 1,225 days |

> **Data Audit Note:** 58 of 60 expected dynamic NIFTY 50 constituents loaded from Yahoo Finance over 2022–2026 (`HDFC.NS` and `LTIM.NS` returned no Yahoo data and are surfaced in `DataAudit.warnings`). Notice also that `^NSEI` is a Price Return Index (ex-dividends), whereas `NIFTYBEES.NS` approximates NIFTY 50 Total Return (TRI). Results include brokerage and slippage costs. Not financial advice.

---

## Model Fitting Micro-Benchmark

Comparing AR(2) model estimation speed across 50 NIFTY constituent stocks (60 trading days matrix per step):

| Model Fitting Engine | Vectorization / Concurrency | Avg Time / Step (50 stocks) | Avg Time / Stock | Speedup |
|---|---|---|---|---|
| **Batched OLS** | SIMD vectorised `numpy.einsum` | **0.348 ms** (0.000348 s) | **0.0070 ms** | **23,291.6× FASTER** |
| **Parallel MLE** | `statsmodels.tsa.arima` (4 Threads) | 8,100.40 ms (8.1004 s) | 162.01 ms | 1.0× (baseline) |
| **Sequential MLE** | `statsmodels.tsa.arima` (Single Thread) | 5,695.50 ms (5.6955 s) | 113.91 ms | 1.42× |

Run the micro-benchmark locally:

```bash
uv run python benchmark_fit_time.py
```

---

## Strategies

### `low_vol`

Ranks all NIFTY 50 stocks by their trailing realized return volatility, selecting the top-10 lowest-volatility stocks to capture the Low-Volatility Anomaly. Positions are weighted inversely to realized volatility.

```yaml
# conf/strategy/low_vol.yaml
name: low_vol
lookback_days: 252      # Trailing days to measure return volatility
top_k: 10
vol_lookback_days: 60
max_weight: 0.20
cash_buffer: 0.05
target_annual_vol: 0.10
```

### `momentum_12_1`

Ranks all NIFTY 50 stocks by their 12-month total return, skipping the most-recent month to avoid short-term reversal. Selects top-10 and weights inversely to realised volatility.

```yaml
# conf/strategy/momentum_12_1.yaml
name: momentum_12_1
lookback_days: 252      # 12-month return window
skip_recent_days: 21    # skip last month (reversal avoidance)
top_k: 10
vol_lookback_days: 60
max_weight: 0.20
cash_buffer: 0.05
target_annual_vol: 0.10
```

### `arima`

Fits an AR(p) model on each stock's log-return history (excluding sparse/pre-IPO tickers rather than filling missing returns with zero), computes a cumulative `forecast_horizon`-step return forecast, and selects the top-k stocks with the highest **positive** forecast.

Two fitting methods:

| `method` | Engine | Speed | Notes |
|---|---|---|---|
| `ols` (default) | Batched numpy einsum + solve | ~0.35 ms / step (~23,000× faster) | Pure AR(p); supports iterated multi-step `forecast_horizon` |
| `mle` | statsmodels ARIMA(p,d,q) | ~8.1 s / step | Full ARIMA with MA terms |

```yaml
# conf/strategy/arima.yaml
name: arima
method: ols          # ols (fast) or mle (statsmodels, slow)
arima_p: 2           # AR lag order
arima_d: 0           # integration order (mle only)
arima_q: 0           # MA order (mle only)
fit_window: 60       # trading days of history fed to model
forecast_horizon: 1  # cumulative forward trading days to forecast (e.g. 1 or 21)
top_k: 10
vol_lookback_days: 60
max_weight: 0.20
cash_buffer: 0.05
target_annual_vol: 0.10
```

---

## Quick Start

**Requirements:** Python 3.14+, [uv](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/your-username/Nifty-Quant.git
cd Nifty-Quant
uv sync
```

### Run a backtest

```bash
# Run Momentum 12-1 with Survivorship Bias-Free Dynamic Universe (stock advisor CLI)
uv run python main.py strategy=momentum_12_1

# Run compact backtest metrics CLI with Next-Open (T+1) execution
uv run python -m nifty_quant.main strategy=momentum_12_1 backtest.execution_timing=next_open

# Run Low-Volatility strategy with custom risk-free rate and rebalance cadence
uv run python main.py strategy=low_vol backtest.rebalance_every=21 metrics.risk_free_rate=0.065

# Run ARIMA with 21-day multi-step horizon matching monthly holding period
uv run python main.py strategy=arima strategy.arima_p=2 strategy.forecast_horizon=21

# Override dates and capital
uv run python main.py backtest.start_date=2022-01-01 backtest.initial_capital=500000

# Compare against NIFTY 50 Price Return (^NSEI) or Total Return proxy (NIFTYBEES.NS)
uv run python benchmark.py --start 2022-01-01 --rf 0.065
uv run python benchmark.py --ticker NIFTYBEES.NS --start 2022-01-01 --rf 0.065
```

### Launch the web dashboard

```bash
uv run uvicorn nifty_quant.web.app:app --reload
```

Navigate to `http://127.0.0.1:8000`.

### Neon and Vercel authentication

The auth tables use Neon Postgres when `DATABASE_URL` is available. The Neon
CLI writes that value to the git-ignored `.env.local` file, which is loaded
automatically for local development. Without it, tests and local development
fall back to SQLite.

#### Local setup

Generate a signing secret with Python (OpenSSL is not required):

```bash
uv run python -c "import secrets; print(secrets.token_hex(32))"
```

Add the generated value to your local `.env.local` file:

```text
SECRET_KEY=<long random JWT signing key>
```

Optionally, configure a demo account to seed automatically on startup and display
with a quick-fill button on `/login`:

```text
DEMO_USER_EMAIL=<demo email address>
DEMO_USER_PASSWORD=<demo password (8-128 chars)>
DEMO_USER_USERNAME=demo
```

The Neon CLI populates these values in `.env.local`:

```text
DATABASE_URL
DATABASE_URL_UNPOOLED
NEON_BRANCH
NEON_BRANCH_ID
NEON_AUTH_BASE_URL
NEON_AUTH_JWKS_URL
```

Run the app locally with:

```bash
uv run uvicorn nifty_quant.web.app:app --reload
```

#### Vercel deployment

In **Vercel → Project → Settings → Environment Variables**, add:

```text
DATABASE_URL=<Neon pooled connection string>
SECRET_KEY=<same or separately generated random JWT secret>
# Optional: enable auto-seeded demo login card on /login
DEMO_USER_EMAIL=<demo email address>
DEMO_USER_PASSWORD=<demo password (8-128 chars)>
DEMO_USER_USERNAME=demo
```

Use the pooled `DATABASE_URL` for application traffic. Keep
`DATABASE_URL_UNPOOLED` for migrations and administrative tasks. Vercel
provides the `VERCEL` environment variable automatically; do not add it
manually.

After adding or changing variables, redeploy:

```bash
vercel --prod
```

Never commit `.env.local`, print connection strings in logs, or paste database
credentials into source control. If a connection string or database password
is exposed, rotate the Neon database password before using the deployment.

---

## Project Structure

```
Nifty-Quant/
├── conf/                              # Hydra config files
│   ├── config.yaml                    # Root config (assembles all modules)
│   ├── backtest/monthly.yaml          # Date range and capital
│   ├── data/yahoo.yaml                # Data provider
│   ├── execution/india_equities.yaml  # Brokerage + slippage
│   ├── portfolio/inverse_vol.yaml     # Sizing parameters
│   ├── strategy/
│   │   ├── arima.yaml                 # AR/ARIMA strategy config
│   │   ├── low_vol.yaml               # Low-Volatility strategy config
│   │   └── momentum_12_1.yaml         # Momentum strategy config
│   ├── universe/
│   │   ├── nifty50.yaml               # Dynamic universe config (survivorship bias-free)
│   │   ├── nifty50_dynamic.yaml       # Alias config (same timeline, different name)
│   │   └── nifty50_timeline.json      # Verified historical reconstitutions (2019-2026)
├── nifty_quant/
│   ├── main.py                        # CLI entry point
│   ├── application/
│   │   ├── backtest_runner.py         # Orchestration layer
│   │   └── job_manager.py             # Async job queue & worker thread pool
│   ├── bootstrap/config_schema.py     # Config validation
│   ├── domain/
│   │   ├── backtest/engine.py         # Strategy-agnostic engine with dynamic constituent filtering
│   │   ├── strategies/
│   │   │   ├── base.py                # Strategy ABC
│   │   │   ├── arima.py               # AR/ARIMA implementation
│   │   │   ├── low_vol.py             # Low-Volatility implementation
│   │   │   ├── momentum_12_1.py       # Momentum 12-1 implementation
│   │   │   └── registry.py            # Factory decorator: name → Strategy instance
│   │   ├── universe/
│   │   │   ├── dynamic_universe.py    # Time-aware constituent resolver with interval bisection
│   │   │   └── factory.py             # Universe provider builder (always dynamic)
│   │   ├── metrics.py                 # Performance metrics
│   │   └── models.py                  # BacktestResult dataclass
│   ├── infrastructure/
│   │   ├── data/
│   │   │   ├── cached_price_repository.py # Interval-aware caching decorator
│   │   │   ├── date_intervals.py          # Date interval math & registry
│   │   │   ├── local_price_store.py       # Consolidated per-symbol storage manager
│   │   │   └── yahoo_price_repository.py  # Upstream Yahoo Finance client
│   │   └── execution/india_equities.py
│   ├── interfaces/
│   │   ├── execution_model.py         # Execution cost interface
│   │   ├── price_repository.py        # Historical price access interface
│   │   └── universe_provider.py       # Universe constituent interface
│   └── web/app.py                     # FastAPI dashboard, REST & WebSocket API
├── data/                              # Local data storage (gitignored)
│   └── cache/
│       ├── intervals.json             # Registry of downloaded date ranges per symbol
│       └── prices/*.csv               # Consolidated per-symbol price series
├── templates/                         # HTML Jinja2 dashboard templates
├── static/                            # Dashboard CSS styles and generated assets
├── nifty_ticker/                      # NSE constituent scraper
└── tests/                             # Unit, integration & async job tests
```

---

## Adding a New Strategy

1. Create `nifty_quant/domain/strategies/my_strategy.py` implementing the `Strategy` ABC and decorating with `@register`:

```python
from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.strategies.registry import register

@register("my_strategy")
class MyStrategy(Strategy):
    signal_label: str = "MY SIGNAL"
    rank_note: str = "Ranked by custom signal score."

    @property
    def min_history_days(self) -> int: ...

    def select_and_weight(self, prices, daily_returns, as_of) -> pd.Series: ...

    def compute_signals(self, prices, daily_returns, as_of) -> dict[str, float]: ...
```

2. Add `conf/strategy/my_strategy.yaml`:

```yaml
name: my_strategy
# ... your params
```

3. Run:

```bash
uv run python main.py strategy=my_strategy
```

---

## Configuration Reference

### `conf/config.yaml` — active strategy and module selection

```yaml
defaults:
  - strategy: low_vol   # ← change to: momentum_12_1 or arima
  - portfolio: inverse_vol
  - backtest: monthly
  - universe: nifty50   # ← survivorship bias-free dynamic universe
  - data: yahoo
  - execution: india_equities
```

### `conf/universe/nifty50.yaml` — survivorship bias-free universe

```yaml
name: nifty50
timeline_file: conf/universe/nifty50_timeline.json
```

Every universe configuration is dynamic by default. There is no static symbols list — all backtests are survivorship bias-free.

```bash
# Both configs point to the same timeline; nifty50_dynamic is an alias
uv run python main.py universe=nifty50
uv run python main.py universe=nifty50_dynamic
```

### `conf/backtest/monthly.yaml`

```yaml
frequency: monthly
start_date: "2022-01-01"
end_date: null           # null = run to today
initial_capital: 1_000_000
rebalance_every: 21      # trading days between rebalances
execution_timing: "close" # "close" (T close) or "next_open" (T+1 open via OHLCV)
```

### `conf/metrics/standard.yaml`

```yaml
risk_free_rate: 0.065     # Annualized India T-bill / MIBOR proxy (6.5%)
annualization_factor: 252 # Trading days per year
```

### `conf/data/yahoo.yaml` — local caching and data provider settings

```yaml
provider: yahoo
adjusted_prices: true
use_cache: true          # enable local interval-aware caching
cache_dir: "data/cache"  # directory for cached OHLCV prices & interval registry
force_refresh: false     # set true to bypass cache and re-download
```

---

## Local Data Store & Interval Caching

To avoid repeatedly re-downloading market data from Yahoo Finance on every backtest run, the framework includes a **Corporate-Action-Safe Interval Caching Layer** (`CachedPriceRepository`):

### How It Works

1. **Interval Registry (`intervals.json`)**: Tracks the exact closed date intervals `[start, end]` downloaded for each symbol. Never permanently caches `date.today()` so incomplete intraday bars are always refreshed on subsequent runs.
2. **Inclusive Yahoo Date Handling & OHLCV Storage**: Advances Yahoo Finance's exclusive `end` parameter by 1 day so inclusive date queries never drop boundary rows, and preserves full OHLCV (`open`, `high`, `low`, `close`, `adj_close`, `volume`) for next-open execution and research diagnostics.
3. **Smart Gap Detection & Stitch Verification**: When querying a date range $[R_{start}, R_{end}]$, it computes missing sub-intervals ($[R_{start}, R_{end}] \setminus \bigcup \mathcal{I}_{covered}$) and anchors each gap against 1 overlapping cached trading date. If Yahoo retroactively restated historical `adj_close` after a split or dividend (`> 0.1%` divergence on the anchor date), the cache automatically triggers a clean full-span replacement for that symbol to prevent artificial jump artifacts.
4. **Consolidated Per-Symbol Storage**: Each ticker has a single continuous time-series (`data/cache/prices/<SYMBOL>.csv` or `.parquet`) with atomic writes, path-traversal validation, isolated zero-volume spike removal, and date deduplication (`keep="last"`).
5. **Seamless Range Merging**: Newly downloaded intervals are merged with existing overlapping or adjacent date ranges.

```bash
# Bypass cache for a single run
uv run python main.py data.force_refresh=true

# Disable caching completely
uv run python main.py data.use_cache=false
```

---

## Architecture

The project is organized around a small application layer that coordinates
domain services and infrastructure adapters. The same backtest pipeline is
available from the CLI and the FastAPI dashboard.

### High-level architecture

```mermaid
flowchart TB
    User[User] --> UI[Web dashboard<br/>Jinja2 + JavaScript]
    CLI[CLI<br/>nifty_quant.main] --> Runner[Backtest runner]
    UI --> Web[FastAPI application]
    Web --> Auth[Auth router<br/>JWT + HTTP-only cookies]
    Web --> Jobs[JobManager<br/>ThreadPoolExecutor]
    Jobs --> Runner
    Web -. status polling .-> Jobs
    Web -. progress WebSocket .-> Jobs

    Runner --> Config[Hydra configuration]
    Runner --> Factory[Strategy and universe factories]
    Factory --> Engine[BacktestEngine]
    Engine --> Strategy[Strategy implementations]
    Engine --> Universe[DynamicUniverseProvider]
    Engine --> Prices[CachedPriceRepository]
    Engine --> Execution[IndiaEquitiesExecutionModel]
    Engine --> Metrics[Performance metrics]

    Prices --> Cache[Local price cache<br/>CSV + interval registry]
    Prices --> Yahoo[Yahoo Finance]

    Auth --> Neon[(Neon Postgres<br/>users + refresh_tokens)]
    Auth -. local fallback .-> SQLite[(SQLite<br/>development/tests)]
    Web --> Templates[Templates + static assets]
```

### UML class diagram

The diagram shows the principal domain abstractions and the adapters that
implement them. Strategies, price repositories, universe providers, and
execution models are interchangeable through their interfaces.

```mermaid
classDiagram
    class BacktestEngine {
        +run(prices, strategy, universe, execution_model)
        +rebalance()
    }
    class Strategy {
        <<abstract>>
        +min_history_days
        +compute_signals()
        +select_and_weight()
    }
    class LowVolatilityStrategy
    class Momentum12_1Strategy
    class ARIMAStrategy
    Strategy <|-- LowVolatilityStrategy
    Strategy <|-- Momentum12_1Strategy
    Strategy <|-- ARIMAStrategy

    class UniverseProvider {
        <<interface>>
        +symbols_on(date)
    }
    class DynamicUniverseProvider
    UniverseProvider <|.. DynamicUniverseProvider

    class PriceRepository {
        <<interface>>
        +get_prices(symbols, start_date, end_date)
    }
    class CachedPriceRepository
    class YahooPriceRepository
    PriceRepository <|.. CachedPriceRepository
    PriceRepository <|.. YahooPriceRepository
    CachedPriceRepository --> YahooPriceRepository : missing intervals
    CachedPriceRepository --> IntervalRegistry
    CachedPriceRepository --> LocalPriceStore

    class ExecutionModel {
        <<interface>>
        +transaction_cost()
        +apply_slippage()
    }
    class IndiaEquitiesExecutionModel
    ExecutionModel <|.. IndiaEquitiesExecutionModel

    class JobManager {
        +submit_job(overrides)
        +get_job(job_id)
        +add_listener(job_id, listener)
    }
    class BacktestSnapshot
    class BacktestResult
    class PerformanceMetrics

    JobManager --> BacktestSnapshot
    BacktestSnapshot --> BacktestResult
    BacktestSnapshot --> PerformanceMetrics
    BacktestEngine --> Strategy
    BacktestEngine --> UniverseProvider
    BacktestEngine --> PriceRepository
    BacktestEngine --> ExecutionModel

    class User {
        +id
        +email
        +username
        +hashed_password
        +is_active
    }
    class RefreshToken {
        +id
        +user_id
        +token_hash
        +expires_at
        +revoked
    }
    User "1" --> "0..*" RefreshToken
```

### Data flow diagram

```mermaid
flowchart LR
    User[User] -->|credentials| AuthAPI[Auth API]
    AuthAPI -->|bcrypt hash / verify| Password[Password service]
    AuthAPI -->|JWT + cookie| Browser[Browser]
    AuthAPI <-->|users and refresh-token hashes| AuthDB[(Neon Postgres)]
    AuthAPI -. local development .-> LocalAuth[(SQLite fallback)]

    User -->|strategy, dates, risk parameters| Dashboard[Dashboard]
    Dashboard -->|POST /api/backtest/run| API[FastAPI API]
    API -->|submit job| Queue[JobManager queue]
    Queue -->|overrides + callback| Runner[Backtest runner]
    Runner -->|load| Hydra[Hydra config]
    Runner -->|build| Engine[Backtest engine]
    Engine -->|constituent lookup| Universe[Dynamic NIFTY 50 timeline]
    Engine -->|price request| Cache[Cached price repository]
    Cache -->|read/write| Files[Local price cache]
    Cache -->|missing ranges| Yahoo[Yahoo Finance]
    Engine -->|signals and weights| Strategy[Selected strategy]
    Engine -->|costs and slippage| Execution[Execution model]
    Engine -->|result| Queue
    Queue -->|status JSON| API
    API -->|polling + WebSocket updates| Dashboard
```

### Request and backtest flow

1. The dashboard authenticates through `/auth/login` or
   `/auth/register`. Passwords are bcrypt-hashed, while access and refresh
   tokens are delivered in HTTP-only cookies.
2. A backtest request reaches `POST /api/backtest/run`. The API submits work
   to `JobManager` so long-running calculations do not block the ASGI event
   loop.
3. `BacktestRunner` loads Hydra configuration, creates the selected strategy
   and dynamic universe provider, and invokes `BacktestEngine`.
4. The cached price repository reads local intervals and downloads only
   missing ranges from Yahoo Finance.
5. The engine evaluates signals, applies portfolio sizing and transaction
   costs, and produces a `BacktestSnapshot`.
6. The API exposes job status through REST and streams progress through
   `/ws/backtest/{job_id}`.

The engine is **strategy-agnostic** — it schedules rebalances, dynamically filters eligible stocks based on index reconstitution on each date, applies costs, and builds the equity curve. All signal generation and sizing live inside the injected `Strategy` object, while compute runs asynchronously off the main ASGI event loop.

---

## Updating the NIFTY 50 Universe

```bash
cd nifty_ticker
python ticket_extractor.py
```

Outputs a timestamped snapshot to `nifty_ticker/nifty_snapshots/`. Copy the symbols into `conf/universe/nifty50.yaml`. Uses `curl_cffi` to replicate Chrome's TLS fingerprint and bypass NSE bot protection.

---

## Running Tests & Benchmarks

```bash
# Run unit and integration tests
uv run pytest tests/ -v

# Run AR model fitting micro-benchmark (Batched OLS vs statsmodels MLE)
uv run python benchmark_fit_time.py
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `yfinance` | Historical price data |
| `pandas` | Data manipulation |
| `numpy` | Numerical computations + vectorised OLS |
| `statsmodels` | ARIMA MLE (optional, `method=mle` only) |
| `hydra-core` | Config management |
| `omegaconf` | Config object model |
| `fastapi` / `uvicorn` | Web dashboard & REST/WebSocket server |
| `httpx2` | Async HTTP client for API testing |
| `curl_cffi` | NSE scraper (Chrome TLS impersonation) |

---

## Known Limitations

- **Upstream Yahoo Finance coverage for delisted/renamed NSE tickers** — Yahoo Finance does not always serve merged or renamed Indian symbols (for example, `HDFC.NS` and `LTIM.NS` currently return empty responses). Every backtest surfaces missing tickers explicitly in `DataAudit.warnings` rather than silently omitting them.
- **Dynamic constituent timeline begins March 2019** — `conf/universe/nifty50_timeline.json` covers verified NSE reconstitutions from `2019-03-29` onward. Requesting an earlier `start_date` projects the earliest snapshot backward and emits an explicit pre-timeline survivorship warning.
- **Simplified Indian equity cost stack** — `IndiaEquitiesExecutionModel` applies linear brokerage + slippage on actual portfolio NAV and drifted turnover, but does not yet itemize NSE statutory delivery charges (STT, stamp duty, exchange/SEBI fees, GST) or ADV-based market impact.
- **Idle cash earns 0%** — uninvested capital from `cash_buffer` and volatility targeting currently earns zero overnight yield (no T-bill / LiquidBees accrual).

---

## Security

### Web Input Validation, XSS Prevention & Storage Hardening

- **Strict API parameter validation (`nifty_quant/web/app.py`)**: All parameters sent to `POST /api/backtest/run` are validated against explicit allow-lists (`available_strategies()`, universe names, execution timing) and numeric/ISO-date bounds before constructing Hydra overrides; invalid inputs return HTTP 422.
- **XSS-safe dashboard rendering (`templates/dashboard.html`)**: Metrics cards, data audit warnings, and holdings rows are built via `document.createElement()`, `textContent`, and `replaceChildren()` with zero `innerHTML` sinks.
- **Defensive HTTP headers (`nifty_quant/web/app.py`)**: All responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, and `Referrer-Policy: same-origin`.
- **Cache path traversal protection (`nifty_quant/infrastructure/data/local_price_store.py`)**: Symbol filenames are sanitized and strictly verified to resolve inside `prices_dir`.

### SQL Injection Prevention (Fixed)

The authentication module (`nifty_quant/auth/models.py`) previously constructed SQL queries by interpolating user-supplied field names directly into the query string. While the field values were properly parameterized, the column names were not validated against an allowlist before interpolation, creating a theoretical SQL injection vector if the lookup field ever came from untrusted input.

**Fix applied:** Both `User.get()` and `RefreshToken.get()` now use strict column allowlists (`_ALLOWED_LOOKUP_FIELDS`) that map external field names to explicit, hardcoded database column names. Any field not in the allowlist raises a `ValueError` before query construction.

```python
# Example: User model allowlist
_ALLOWED_LOOKUP_FIELDS: ClassVar[dict[str, str]] = {
    "email": "email",
    "id": "id",
}

column = cls._ALLOWED_LOOKUP_FIELDS.get(field)
if column is None:
    raise ValueError(f"Unsupported user lookup field: {field}")

# Column name is now guaranteed safe for interpolation
query = f"SELECT ... FROM users WHERE {column} = {ph}"
```

This defense-in-depth measure ensures that even if future code paths pass unvalidated field names, the query cannot be manipulated to target arbitrary columns or inject SQL fragments.

---

## Disclaimer

For educational and research purposes only. Past backtest performance is not indicative of future results. Not financial advice.
