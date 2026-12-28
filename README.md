# Nifty-Quant

[![Python 3.14+](https://img.shields.io/badge/Python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A systematic, **multi-strategy** backtesting framework for the NSE NIFTY 50 universe, built in Python. Strategies are plug-in modules selected at runtime via Hydra config or the web UI — no code changes required to switch between them.

---

## Features

- **Decoupled Alpha & Portfolio Architecture** — 5 built-in `AlphaModel` strategies (`multi_factor` default, `mean_reversion`, `low_vol`, `momentum_12_1`, Ridge `arima`) are cleanly decoupled from 5 `PortfolioConstructor` models (`equal_weight`, `inverse_vol`, `signal_tilted`, `min_variance`, `risk_parity`) via `ComposedStrategy`. Includes pure-NumPy analytical **Ledoit-Wolf shrinkage** / EWMA covariance, **full 100% weight reconciliation** (`top_k=15`, `cash_buffer=0.0`, `target_annual_vol=null` by default, with explicit `CASH (T-Bill / Reserve)` + `100.00%` total rows), and **turnover controls** (rank-based hysteresis `buffer_k` and trade deadband `min_trade_delta`).
- **Pre-Backtest & Embedded Signal Lab (`SignalAnalyzer`)** — persists full rebalance signal panels (`date × symbol`) to compute **Spearman Rank IC**, Pearson IC, **ICIR**, t-stat, hit rate, **multi-horizon IC decay** (`1d / 5d / 10d / 21d / 63d`), **Q1–Q5 quintile return spreads & monotonicity**, lag-1 **rank autocorrelation**, and **cross-signal correlation matrices** via CLI (`python -m nifty_quant.research.signals`), Python API, or Web UI (`POST /api/signals/compare`).
- **Integrated Dual Benchmarks & Deep Diagnostics** — compares every backtest against both a configurable market benchmark (default **`NIFTYBEES.NS`** TRI proxy, or `^NSEI`) and a zero-download **Dynamic Equal-Weight NIFTY 50** baseline (with automatic fallback on ticker failure). Computes **Alpha, Beta, Tracking Error, Information Ratio, Up/Down Capture, Active Share**, **Tail Risk** (Skew, Excess Kurtosis, 95%/99% CVaR, Ulcer Index), **Top-5 Drawdown Episodes**, **Rolling 6M Stability**, **Monthly Return Heatmap**, and **Gross-to-Net Cost/Cash Attribution**.
- **Library-First Python Research API** — Hydra-free `nifty_quant.research` (`run_backtest`, `analyze_signal`, `compare_signals`) safe for Jupyter notebooks and parallel parameter loops.
- **Survivorship Bias-Free Dynamic Universe** — tracks official semi-annual NSE reconstitutions, corporate actions, ticker rename aliases (`LTIM.NS → LTM.NS`, `IBULHSGFIN.NS → SAMMAANCAP.NS`), and official NSE bhavcopy pre-merger history for `HDFC.NS` (`data/manual_prices/HDFC.NS.csv`, `2017-01-02 → 2023-07-12`) across 2019–2026, triggering immediate exit when a held stock leaves the index or delists.
- **Research-Grade Simulation Accounting** — dynamically sizes pre-evaluation warmup windows and excludes warmup bars from returns/metrics; models true **share-drifting weights** between rebalances with drift-inclusive turnover, NAV-scaled costs, and **daily risk-free (`Rf`) yield accrual on idle cash reserves**; supports both **Close (`T`)** and **Next Open (`T+1`)** execution using split/dividend-adjusted OHLCV.
- **Data Coverage & Integrity Audit** — every run emits a `DataAudit` summary reporting loaded vs. expected constituents, missing/delisted symbols, bounded interior stale-price fills, execution timing, benchmark fallbacks, and explicit warnings if `start_date` precedes the verified March 2019 reconstitution timeline.
- **Calibrated Risk Metrics** — wires `conf/metrics/standard.yaml` (`Rf = 6.50%`, 252 trading days), target semi-deviation Sortino ratio, and annualized one-way turnover consistently across CLI, dashboard, and `benchmark.py`.
- **Corporate-Action-Safe Interval Data Cache** — stores full OHLCV per symbol with stat-validated in-memory LRU caching (~20 ms warm reads for 63 symbols), short-TTL tail-check memoization (`tail_checks.json`), confirmed-bar-only stitch checks (avoiding false intraday full refreshes on retroactive split/dividend checks), thread-safe atomic writes, and an outer `ManualPriceRepository` CSV overlay for tickers purged by Yahoo Finance.
- **3-Tab Interactive Research Web Workbench** — FastAPI + Jinja2 + WebSocket UI with **Overview & Benchmarks** (multi-line Equity + Underwater Drawdown), **Signal Lab** (IC Decay, Quintiles, Compare All Signals), and **Attribution & Stability** (Rolling 6M, Monthly Heatmap, Top-5 Drawdowns, Gross→Net drag) rendered via zero-dependency SVGs (`document.createElementNS`) and XSS-safe DOM APIs.

---

## Backtest Results

All strategy runs below use warmup-free evaluation windows, the default `inverse_vol` portfolio constructor (`top_k = 15`, `max_weight = 0.20`, `cash_buffer = 0.0`, `target_annual_vol = null` — 100% invested), share-drifting accounting, NAV-scaled brokerage (3 bps) + slippage (5 bps), risk-free cash accrual (`Rf = 6.50%`), and 252 trading days/year.

### Default Window (Jan 2022 – Dec 2026: `2022-01-03 → 2026-12-24`, 1,230 days)

| Metric | Multi-Factor (Close, default) | Multi-Factor (Next Open) | Mean Reversion (Close) | Low Vol Downside (Close) | Low Vol Downside (Next Open) | Momentum 12-1 (Close) | AR(2) Ridge (252d / 21d) | `NIFTYBEES.NS` (TRI proxy) | NIFTY 50 (`^NSEI`, PR) | EW NIFTY 50 (Dynamic) |
|---|---|---|---|---|---|---|---|---|---|---|
| Total return | **+67.68%** | +61.89% | +67.65% | +62.48% | +59.00% | +49.05% | +64.70% | +51.28% | +43.43% | +78.30% |
| Annual return (252d) | **+11.17%** | +10.37% | **+11.17%** | +10.46% | +9.97% | +8.52% | +10.76% | +8.85% | +7.67% | +12.58% |
| Annual volatility | 13.75% | 13.76% | 14.44% | **11.88%** | **11.85%** | 16.35% | 15.83% | 12.60% | 13.81% | 13.83% |
| Downside vol (MAR=`Rf`) | 9.80% | 9.84% | 10.18% | **8.45%** | **8.45%** | 12.19% | 11.78% | 8.92% | 9.91% | 9.94% |
| Sharpe ratio (`Rf = 6.5%`) | **+0.37** | +0.31 | +0.36 | +0.35 | +0.31 | +0.18 | +0.31 | +0.22 | +0.13 | +0.46 |
| Sortino ratio | **+0.51** | +0.44 | +0.50 | +0.49 | +0.44 | +0.25 | +0.42 | +0.31 | +0.19 | +0.63 |
| Max drawdown | −19.48% | −21.02% | −18.61% | −18.55% | **−18.21%** | −25.73% | −24.04% | −15.73% | −16.47% | −17.96% |
| Calmar ratio | +0.57 | +0.49 | **+0.60** | +0.56 | +0.55 | +0.33 | +0.45 | +0.56 | +0.47 | +0.70 |
| Alpha p.a. (vs TRI) | **+2.38%** | +1.67% | +2.36% | +1.91% | +1.47% | −0.04% | +2.07% | — | — | — |
| Turnover (p.a., 1-way) | 682.39% | 672.07% | 893.69% | **175.14%** | 183.06% | 324.09% | 307.55% | — | — | — |

### Full Verified Dynamic Timeline (Apr 2019 – Dec 2026: `2019-04-01 → 2026-12-24`, 1,912 days)

Strictly post-reconstitution timeline (`>= 2019-03-29`, zero warmup cash days, zero pre-timeline survivorship projection):

| Metric | Multi-Factor (Close) | Mean Reversion (Close) | Low Vol Downside (Close) | Momentum 12-1 (Close) | AR(2) Ridge (252d / 21d) | `NIFTYBEES.NS` (TRI proxy) | NIFTY 50 (`^NSEI`, PR) | EW NIFTY 50 (Dynamic) |
|---|---|---|---|---|---|---|---|---|
| Total return | +158.56% | +164.63% | **+174.29%** | +121.30% | +140.76% | +136.35% | +116.64% | +189.63% |
| Annual return (252d) | +13.34% | +13.69% | **+14.22%** | +11.04% | +12.28% | +12.00% | +10.73% | +15.05% |
| Annual volatility | 17.99% | 18.97% | **14.70%** | 18.62% | 18.19% | 15.59% | 17.42% | 17.39% |
| Sharpe ratio (`Rf = 6.5%`) | +0.43 | +0.43 | **+0.54** | +0.31 | +0.37 | +0.39 | +0.30 | +0.52 |
| Sortino ratio | +0.57 | +0.58 | **+0.75** | +0.41 | +0.50 | +0.53 | +0.41 | +0.70 |
| Max drawdown | −39.78% | −43.52% | **−29.27%** | −36.04% | −33.60% | −36.34% | −38.44% | −39.01% |
| Calmar ratio | +0.34 | +0.31 | **+0.49** | +0.31 | +0.37 | +0.33 | +0.28 | +0.39 |
| Alpha p.a. / Beta (vs TRI) | +1.49% / 1.02 | +1.66% / 1.07 | **+3.05% / 0.80** | −0.51% / 1.03 | +0.88% / 0.97 | — | — | — |
| Turnover (p.a., 1-way) | 684.40% | 914.50% | **174.11%** | 316.42% | 317.23% | — | — | — |

> **Data Audit Note:** All **61 of 61** expected dynamic NIFTY 50 constituents loaded over 2022–2026 and all **67 of 67** over Apr 2019–2026 with **zero missing-constituent warnings**. `HDFC.NS` (merged into `HDFCBANK.NS` on `2023-07-13`) is served from `data/manual_prices/HDFC.NS.csv` (official NSE bhavcopies, dividend-adjusted, `2017-01-02 → 2023-07-12`), and renamed tickers `LTIM.NS → LTM.NS` and `IBULHSGFIN.NS → SAMMAANCAP.NS` are resolved via `symbol_aliases`. Multi-bar corporate-action price spikes (e.g., `NIFTYBEES.NS` on `2019-12-19/20`) are automatically filtered during data hygiene. Notice that `^NSEI` is a Price Return Index (ex-dividends), whereas `NIFTYBEES.NS` approximates NIFTY 50 Total Return (TRI). Results include brokerage and slippage costs. Not financial advice.

### Portfolio Constructor Ablation (`multi_factor`, 2022–2026 vs. `NIFTYBEES.NS`)

Decoupling alpha generation from `conf/portfolio/*.yaml` enables controlled ablations holding the exact same `multi_factor` signal constant (`top_k = 15`, `max_weight = 0.20`, `cash_buffer = 0.0`, `target_annual_vol = null`, Ledoit-Wolf shrinkage covariance, `Rf = 6.50%`):

| Portfolio Constructor | Total Return | Annual Return | Ann. Vol | Sharpe | Max DD | Turnover p.a. | Alpha p.a. | Beta | Info Ratio | Active Share (EW) | Cost Drag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`equal_weight`** | **+70.21%** | **+11.51%** | 14.36% | **+0.38** | −20.05% | 681.6% | **+2.67%** | 0.99 | **+0.38** | 70.0% | 122.3 bps/yr |
| `inverse_vol` (default) | +67.68% | +11.17% | 13.75% | +0.37 | −19.48% | 682.4% | +2.38% | 0.96 | +0.34 | 70.0% | 122.1 bps/yr |
| `inverse_vol` (`buffer_k=20`) | +66.52% | +11.01% | 13.60% | +0.36 | −20.89% | **529.3%** | +2.25% | 0.94 | +0.32 | 70.0% | **94.5 bps/yr** |
| `signal_tilted` (`temp=0.5`, rank) | +59.28% | +10.01% | 14.65% | +0.28 | −22.40% | 784.6% | +1.36% | 0.99 | +0.17 | 70.0% | 139.0 bps/yr |
| `min_variance` (SLSQP) | +58.16% | +9.85% | **12.93%** | +0.29 | −21.36% | 768.4% | +1.43% | **0.83** | +0.12 | 77.5% | 135.9 bps/yr |
| `risk_parity` (ERC) | +65.57% | +10.88% | 13.57% | +0.35 | **−19.28%** | 696.7% | +2.15% | 0.94 | +0.29 | 70.0% | 124.3 bps/yr |

### Cross-Signal Diagnostics (21d Horizon)

Generated via `uv run python -m nifty_quant.research.signals --compare --start 2019-04-01 --end 2026-12-24` (92 rebalances) and `--start 2022-01-01 --end 2026-12-24` (59 rebalances):

**Full Verified Timeline (Apr 2019 – Dec 2026, 92 rebalances):**

| Signal | Mean Rank IC (21d) | ICIR | Hit Rate | Q5 − Q1 Spread (p.a.) | Monotonicity | Rank Autocorr (lag 1) |
|---|---|---|---|---|---|---|
| `mean_reversion` | **+0.0246** | **+0.125** | 57.1% | +2.04% | **+0.90** | −0.028 |
| `multi_factor` | +0.0203 | +0.098 | 52.7% | **+5.06%** | +0.10 | +0.394 |
| `arima` (Ridge) | +0.0152 | +0.063 | **59.3%** | −0.55% | +0.20 | +0.886 |
| `momentum_12_1` | +0.0103 | +0.044 | 49.5% | −0.96% | −0.10 | +0.888 |
| `low_vol` (downside) | −0.0073 | −0.030 | 46.2% | −5.17% | −0.40 | **+0.968** |

**Default Window (Jan 2022 – Dec 2026, 59 rebalances):**

| Signal | Mean Rank IC (21d) | ICIR | Hit Rate | Q5 − Q1 Spread (p.a.) | Monotonicity | Rank Autocorr (lag 1) |
|---|---|---|---|---|---|---|
| `mean_reversion` | **+0.0090** | **+0.048** | 48.3% | **+6.37%** | **+0.30** | −0.008 |
| `low_vol` (downside) | −0.0096 | −0.044 | **50.0%** | −7.98% | −0.10 | **+0.965** |
| `arima` (Ridge) | −0.0096 | −0.048 | 43.1% | −3.53% | −0.50 | +0.885 |
| `multi_factor` | −0.0146 | −0.075 | 44.8% | −6.49% | −0.50 | +0.400 |
| `momentum_12_1` | −0.0234 | −0.106 | 43.1% | +1.40% | −0.20 | +0.883 |

Key pairwise cross-sectional Spearman rank correlations (Apr 2019 – Dec 2026): `mean_reversion ↔ momentum_12_1 = −0.009`, `mean_reversion ↔ low_vol = −0.079`, `low_vol ↔ momentum_12_1 = +0.204`, `arima ↔ momentum_12_1 = +0.883`, and `multi_factor` blends all three orthogonal pillars (`+0.591` with `mean_reversion`, `+0.638` with `momentum_12_1`, `+0.469` with `low_vol`).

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

## Strategies & Portfolio Constructors

Signal generation (`conf/strategy/*.yaml`) is decoupled from portfolio sizing (`conf/portfolio/*.yaml`). Legacy `strategy.top_k=...` / `strategy.max_weight=...` CLI overrides are automatically translated to `portfolio.*` with a deprecation log.

### `multi_factor` (default)

Cross-sectional rank-standardized composite blending three orthogonal equity premia: short-term mean reversion (`0.40`), medium-term 12-1 momentum (`0.35`), and defensive downside low-volatility (`0.25`).

```yaml
# conf/strategy/multi_factor.yaml
name: multi_factor
momentum_lookback: 252
skip_recent_days: 21
reversion_lookback: 21
low_vol_lookback: 252
reversion_weight: 0.40
momentum_weight: 0.35
low_vol_weight: 0.25
```

### `mean_reversion`

Volatility-scaled short-term reversal (Jegadeesh 1990): ranks large-cap NIFTY 50 constituents by the negative of trailing `lookback_days` return normalized by trailing `vol_window` realized volatility so transient pullbacks are favored without loading on distressed names.

```yaml
# conf/strategy/mean_reversion.yaml
name: mean_reversion
lookback_days: 21
vol_window: 60
```

### `low_vol`

Ranks NIFTY 50 stocks by inverse trailing volatility (higher `INV VOL` decimal score = lower risk). Defaults to `vol_measure: downside` (downside semi-volatility) so upside rallies are not penalized, with `vol_measure: total` available as an option.

```yaml
# conf/strategy/low_vol.yaml
name: low_vol
lookback_days: 252
vol_measure: downside
```

### `momentum_12_1`

Ranks NIFTY 50 stocks by 12-month total return, skipping the most recent month to avoid short-term reversal.

```yaml
# conf/strategy/momentum_12_1.yaml
name: momentum_12_1
lookback_days: 252
skip_recent_days: 21
```

### `arima`

Fits a scale-invariant Ridge-regularized AR(p) model (or statsmodels ARIMA via `method=mle`) on each stock's log-return history (excluding sparse/pre-IPO tickers rather than filling missing returns with zero), computes an iterated cumulative `forecast_horizon`-step return forecast, and selects symbols with positive expected return forecasts.

Two fitting methods:

| `method` | Engine | Speed | Notes |
|---|---|---|---|
| `ols` (default) | Batched numpy einsum + Ridge solve | ~0.20–0.35 ms / step (~23,000× faster) | Pure AR(p) with scale-invariant lag shrinkage (`ridge_alpha`) and multi-step `forecast_horizon` |
| `mle` | statsmodels ARIMA(p,d,q) | ~8.1 s / step | Full ARIMA with MA terms |

```yaml
# conf/strategy/arima.yaml
name: arima
method: ols
arima_p: 2
arima_d: 0
arima_q: 0
fit_window: 252
forecast_horizon: 21
ridge_alpha: 5.0
max_workers: 4
```

### Portfolio Constructors (`conf/portfolio/*.yaml`)

All 5 constructors default to **`top_k: 15`**, **`max_weight: 0.20`**, **`cash_buffer: 0.0`**, **`target_annual_vol: null`** (fully invested 100.00% equity unless explicitly configured otherwise), and share rank hysteresis (`buffer_k`), weight deadband (`min_trade_delta`), strict iterative `max_weight` caps, and Ledoit-Wolf / EWMA / Sample covariance volatility targeting:

| Config | Method | Description |
|---|---|---|
| `portfolio=equal_weight` | `equal_weight` | Equal `1/K` raw weights (baseline to isolate selection alpha) |
| `portfolio=inverse_vol` | `inverse_vol` | Inverse trailing realized volatility (default) |
| `portfolio=signal_tilted` | `signal_tilted` | Outlier-resistant cross-sectional rank-standardized softmax tilt (`temperature`, default `0.5`, exposed in the web UI) |
| `portfolio=min_variance` | `min_variance` | Long-only Minimum Variance via SLSQP over shrinkage covariance |
| `portfolio=risk_parity` | `risk_parity` | Long-only Equal Risk Contribution (ERC) via SLSQP over shrinkage covariance |

---

## Quick Start

**Requirements:** Python 3.14+, [uv](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/your-username/Nifty-Quant.git
cd Nifty-Quant
uv sync
```

### Run a backtest & Signal Lab

```bash
# Run default Multi-Factor Composite with Inverse-Vol sizing and NIFTYBEES TRI benchmark
uv run python main.py

# Run Multi-Factor with Risk Parity, rank hysteresis (buffer_k=20), and NIFTYBEES TRI benchmark
uv run python main.py strategy=multi_factor portfolio=risk_parity portfolio.buffer_k=20 benchmark=niftybees

# Run compact backtest metrics CLI with Next-Open (T+1) execution and Downside Low-Vol
uv run python -m nifty_quant.main strategy=low_vol portfolio=inverse_vol backtest.execution_timing=next_open

# Run Standalone Signal Lab (IC decay across 1d/5d/10d/21d/63d & Q1-Q5 quintiles)
uv run python -m nifty_quant.research.signals --strategy multi_factor --start 2022-01-01

# Compare ALL 5 registered alpha signals & print cross-signal Spearman correlation matrix
uv run python -m nifty_quant.research.signals --compare --start 2019-04-01

# Standalone NIFTY 50 benchmark comparison (^NSEI Price Return or NIFTYBEES.NS TRI proxy)
uv run python benchmark.py --ticker NIFTYBEES.NS --start 2022-01-01 --rf 0.065
```

### Python Research API (Notebooks & Scripts)

```python
from nifty_quant.research import run_backtest, analyze_signal, compare_signals

# Hydra-free programmatic backtest with full diagnostics & signal panel (default strategy="multi_factor")
snap = run_backtest(
    strategy="multi_factor",
    portfolio="risk_parity",
    benchmark="niftybees",
    start_date="2022-01-01",
    portfolio_params={"top_k": 15, "buffer_k": 20, "min_trade_delta": 0.01},
)
print(snap.metrics, snap.diagnostics.active_vs_primary, snap.signal_diagnostics)

# Evaluate raw alpha signals & pairwise rank correlations without portfolio simulation
cmp = compare_signals(start_date="2019-04-01", sample_every=21)
print(cmp.correlation_matrix)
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
│   ├── backtest/monthly.yaml          # Date range, cadence, execution_timing
│   ├── benchmark/                     # niftybees.yaml, nifty50_pr.yaml, equal_weight.yaml
│   ├── data/yahoo.yaml                # Data provider & cache settings
│   ├── execution/india_equities.yaml  # Brokerage + slippage
│   ├── metrics/standard.yaml          # Risk-free rate (6.5%) & annualization (252)
│   ├── portfolio/                     # equal_weight, inverse_vol, signal_tilted, min_variance, risk_parity
│   ├── strategy/                      # Signal-only configs: multi_factor, mean_reversion, low_vol, momentum_12_1, arima
│   ├── universe/
│   │   ├── nifty50.yaml               # Dynamic universe config (survivorship bias-free)
│   │   ├── nifty50_dynamic.yaml       # Alias config (same timeline, different name)
│   │   └── nifty50_timeline.json      # Verified historical reconstitutions & rename aliases (2019-2026)
├── nifty_quant/
│   ├── main.py                        # Compact backtest CLI entry point
│   ├── application/
│   │   ├── backtest_runner.py         # Orchestration & Hydra-free execute_backtest_config
│   │   └── job_manager.py             # Async job queue (backtests + signal comparison)
│   ├── bootstrap/config_schema.py     # Config dataclasses
│   ├── domain/
│   │   ├── backtest/engine.py         # Share-drifting engine with Rf cash yield, signal_panel & gross_returns
│   │   ├── benchmarks.py              # Dual benchmarks (NIFTYBEES/ticker + Dynamic Equal-Weight)
│   │   ├── diagnostics.py             # Active/tail metrics, drawdowns, rolling, heatmap, attribution
│   │   ├── portfolio/                 # Covariance shrinkage + 5 PortfolioConstructor models + registry
│   │   ├── signals/                   # SignalAnalyzer (IC decay, quintiles, rank correlation)
│   │   ├── strategies/                # AlphaModel, ComposedStrategy, multi_factor, mean_reversion, low_vol, momentum_12_1, arima
│   │   ├── universe/                  # DynamicUniverseProvider + factory
│   │   ├── metrics.py                 # Performance metrics (Rf-aware Sharpe, semi-dev Sortino)
│   │   └── models.py                  # BacktestResult & DataAudit dataclasses
│   ├── research/
│   │   ├── api.py                     # Hydra-free run_backtest(), analyze_signal(), compare_signals()
│   │   └── signals.py                 # Standalone Signal Lab CLI (python -m nifty_quant.research.signals)
│   ├── infrastructure/
│   │   ├── data/                      # ManualPriceRepository, CachedPriceRepository, LocalPriceStore, YahooPriceRepository
│   │   └── execution/india_equities.py
│   ├── interfaces/                    # ExecutionModel, PriceRepository, UniverseProvider ABCs
│   └── web/app.py                     # FastAPI 3-tab workbench, REST (/api/backtest, /api/signals) & WS
├── data/
│   ├── manual_prices/                 # Tracked static CSV overlays for purged tickers
│   │   └── HDFC.NS.csv                # Official NSE bhavcopy history (2017-01-02 → 2023-07-12, div-adjusted)
│   └── cache/                         # Local runtime cache (gitignored)
│       ├── intervals.json             # Registry of downloaded date ranges per symbol
│       ├── tail_checks.json           # Short-TTL (15 min) memo of recent tail/holiday checks
│       └── prices/*.csv               # Consolidated per-symbol price series
├── scripts/
│   └── fetch_hdfc_bhavcopy.py         # NSE bhavcopy fetcher with dividend adjustment & integrity checks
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
    signal_format: str = "percent"  # "percent" or "decimal"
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

### `conf/config.yaml` — active strategy, portfolio, benchmark, and module selection

```yaml
defaults:
  - universe: nifty50         # survivorship bias-free dynamic universe
  - data: yahoo
  - strategy: multi_factor    # multi_factor | mean_reversion | low_vol | momentum_12_1 | arima
  - portfolio: inverse_vol    # equal_weight | inverse_vol | signal_tilted | min_variance | risk_parity
  - benchmark: niftybees      # niftybees | nifty50_pr | equal_weight
  - execution: india_equities
  - backtest: monthly
  - metrics: standard
  - runtime: default
```

### `conf/portfolio/inverse_vol.yaml` — default portfolio sizing & risk overlays

```yaml
method: inverse_vol
top_k: 15
buffer_k: null            # optional rank hysteresis (>= top_k)
min_trade_delta: 0.0      # optional trade deadband
vol_lookback_days: 60
max_weight: 0.20
cash_buffer: 0.0          # 0.0 = fully invested (100.00% equity)
target_annual_vol: null   # optional ex-ante vol cap (null = off)
cov_estimator: ledoit_wolf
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

To avoid repeatedly re-downloading market data from Yahoo Finance on every backtest run, the framework stacks **`ManualPriceRepository` → `CachedPriceRepository` → `YahooPriceRepository`**:

### How It Works

1. **Interval Registry (`intervals.json`) & Tail-Check Memo (`tail_checks.json`)**: Tracks the exact closed date intervals `[start, end]` downloaded for each symbol. Never permanently caches `date.today()` so incomplete intraday bars are always refreshed on subsequent runs. Short recent tail gaps (weekends, holidays, or today's bar — ≤ 14 days, ending within 7 days of `today`) are memoized for 15 minutes (`tail_recheck_seconds = 900`) so back-to-back requests skip redundant network calls. Cold multi-year gaps and failed batches are never poisoned into the memo, and stale non-today entries are pruned automatically.
2. **Stat-Validated In-Memory Cache & Fast Read Path**: `LocalPriceStore` maintains a thread-safe mtime+size LRU cache (512 entries, returning defensive copies), parses `%Y-%m-%d` CSV dates via a fast path, slices with `Timestamp` bounds, parallelizes cold disk reads via `read_many()`, and uses a NumPy ratio pre-check inside `remove_isolated_price_spikes()` to skip full pandas validation when no consecutive valid bars move by ≥ 3× (~1.16 s → **~20 ms** warm reads across 63 cached symbols).
3. **Inclusive Yahoo Date Handling & Confirmed-Bar Stitch Verification**: Advances Yahoo Finance's exclusive `end` parameter by 1 day so inclusive date queries never drop boundary rows, and preserves full OHLCV. When querying a date range $[R_{start}, R_{end}]$, it computes missing sub-intervals ($[R_{start}, R_{end}] \setminus \bigcup \mathcal{I}_{covered}$) and anchors each gap against 1 overlapping **confirmed** cached trading date (strictly before `today` and recorded in `intervals.json`) — preventing unconfirmed intraday moves from falsely triggering full-history refreshes while still catching genuine retroactive split/dividend restatements (`> 0.1%` divergence).
4. **Concurrency Safety & Outage Guards**: Per-cache-directory `RLock` coordination reloads and merges `intervals.json` / `tail_checks.json` before saving via unique PID/thread/UUID temp files and atomic `replace()`, preventing races across `JobManager`'s worker pool. `YahooPriceRepository` filters captured logs per thread with a refcounted lock, avoids double-retrying single-symbol queries, and probes only one ticker when a large batch (`> 3` symbols) fails completely.
5. **Outer Manual Price Overlay (`ManualPriceRepository`)**: Sits *outside* `CachedPriceRepository` so dropping, editing, or deleting `data/manual_prices/<SYMBOL>.csv` (resolved against repo root regardless of CWD) takes effect immediately without cache-miss loops or stale TTLs. Used to supply official pre-merger NSE bhavcopy history for `HDFC.NS` (`2017-01-02 → 2023-07-12`, dividend-adjusted, 1,615 trading days). Symbols listed in `unavailable_symbols` in `conf/universe/nifty50_timeline.json` skip Yahoo and cache-miss logging entirely when no manual CSV is present.

```bash
# Refresh static HDFC.NS history from official NSE bhavcopy archives
uv run --offline python scripts/fetch_hdfc_bhavcopy.py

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
    Engine --> Prices[ManualPriceRepository]
    Engine --> Execution[IndiaEquitiesExecutionModel]
    Engine --> Metrics[Performance metrics]

    Prices --> Manual[data/manual_prices/*.csv<br/>e.g. HDFC.NS bhavcopy]
    Prices --> CacheRepo[CachedPriceRepository]
    CacheRepo --> Cache[Local price cache<br/>CSV + intervals + tail_checks]
    CacheRepo --> Yahoo[Yahoo Finance]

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
    class MultiFactorStrategy
    class MeanReversionStrategy
    class LowVolatilityStrategy
    class Momentum12_1Strategy
    class ARIMAStrategy
    Strategy <|-- MultiFactorStrategy
    Strategy <|-- MeanReversionStrategy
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
    class ManualPriceRepository
    class CachedPriceRepository
    class YahooPriceRepository
    PriceRepository <|.. ManualPriceRepository
    PriceRepository <|.. CachedPriceRepository
    PriceRepository <|.. YahooPriceRepository
    ManualPriceRepository --> CachedPriceRepository : non-manual symbols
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
    Engine -->|price request| ManualOverlay[Manual price repository]
    ManualOverlay -->|static CSV e.g. HDFC.NS| ManualFiles[data/manual_prices]
    ManualOverlay -->|remaining symbols| Cache[Cached price repository]
    Cache -->|read/write + LRU| Files[Local price cache]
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
4. The price repository stack checks `data/manual_prices/<SYMBOL>.csv` first (e.g. official NSE bhavcopy history for `HDFC.NS`), then serves remaining symbols from `CachedPriceRepository`'s stat-validated in-memory LRU cache / local disk store, downloading only missing ranges from Yahoo Finance.
5. The engine evaluates signals, applies portfolio sizing and transaction
   costs, and produces a `BacktestSnapshot`.
6. The API exposes job status through REST and streams progress through
   `/ws/backtest/{job_id}`.

The engine is **strategy-agnostic** — it schedules rebalances, dynamically filters eligible stocks based on index reconstitution on each date, applies costs, and builds the equity curve. All signal generation and sizing live inside the injected `Strategy` object, while compute runs asynchronously off the main ASGI event loop.

---

## Updating the NIFTY 50 Universe

```bash
# Fetch and save a timestamped snapshot under nifty_ticker/nifty_snapshots/
uv run python nifty_ticker/ticket_extractor.py

# Fetch, save a snapshot, and append any diff to conf/universe/nifty50_timeline.json
uv run python nifty_ticker/ticket_extractor.py --sync-timeline --effective-date YYYY-MM-DD --reason "Semi-annual index review"
```

Outputs timestamped UTF-8 CSV and YAML snapshots to `nifty_ticker/nifty_snapshots/` (override with `--output-dir`). When `--sync-timeline` is passed, any constituent additions/removals relative to the active set on `--effective-date` are validated with `DynamicUniverseProvider` and appended atomically to `conf/universe/nifty50_timeline.json`. Uses `curl_cffi` to replicate Chrome's TLS fingerprint and bypass NSE bot protection.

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

- **Upstream Yahoo Finance coverage for delisted/merged NSE tickers** — Yahoo Finance purges some merged Indian symbols (for example, `HDFC.NS` returns empty responses across `.NS`/`.BO`). `HDFC.NS` is now covered via `data/manual_prices/HDFC.NS.csv` (official NSE bhavcopies, dividend-adjusted, `2017-01-02 → 2023-07-12`), and renamed tickers such as `LTIM.NS → LTM.NS` and `IBULHSGFIN.NS → SAMMAANCAP.NS` are mapped transparently via `symbol_aliases`. Any future purged tickers can be declared under `unavailable_symbols` in `conf/universe/nifty50_timeline.json` (suppressing noisy failed downloads) and optionally supplied as CSVs in `data/manual_prices/`; unexpected missing tickers are surfaced explicitly in `DataAudit.warnings`.
- **Dynamic constituent timeline begins March 2019** — `conf/universe/nifty50_timeline.json` covers verified NSE reconstitutions from `2019-03-29` onward. Requesting an earlier `start_date` projects the earliest snapshot backward and emits an explicit pre-timeline survivorship warning.
- **Simplified Indian equity cost stack** — `IndiaEquitiesExecutionModel` applies linear brokerage + slippage on actual portfolio NAV and drifted turnover, but does not yet itemize NSE statutory delivery charges (STT, stamp duty, exchange/SEBI fees, GST) or ADV-based market impact.
- **Simplified risk-free cash yield accrual (`Rf`)** — uninvested capital (from `cash_buffer`, optional `target_annual_vol` de-risking, or leading warmup days) accrues daily risk-free yield at `risk_free_rate / annualization_factor` (default `6.50% / 252`) in both `close` and `next_open` execution modes, modeling a flat T-bill / LiquidBees sleeve without modeling time-varying RBI repo curves, overnight liquidity spreads, or interest taxation.

---

## Security

### Web Input Validation, XSS Prevention & Storage Hardening

- **Strict API parameter validation (`nifty_quant/web/app.py`)**: All parameters sent to `POST /api/backtest/run` and `POST /api/signals/compare` are validated against explicit allow-lists (`available_strategies()`, `available_portfolios()`, universe names, execution timing, `vol_measure`, `cov_estimator`) and finite numeric/ISO-date bounds (rejecting booleans, `NaN`/`Inf`, non-integer floats for integer fields, out-of-range `signal_tilted` `temperature ∈ [0.05, 5.0]`, and `buffer_k < top_k`) before constructing Hydra overrides; invalid inputs return HTTP 422.
- **XSS-safe dashboard rendering (`templates/dashboard.html`)**: Metrics cards, data audit warnings, and holdings rows are built via `document.createElement()`, `textContent`, and `replaceChildren()` with zero `innerHTML` sinks.
- **Defensive HTTP headers (`nifty_quant/web/app.py`)**: All responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, and `Referrer-Policy: same-origin`.
- **Cache & manual CSV path traversal protection (`local_price_store.py`, `manual_price_repository.py`)**: Symbol filenames are sanitized, `..`/`.`/empty names are rejected, and resolved paths (including symlinks) are strictly verified to stay inside `prices_dir` / `manual_dir` via `resolve().is_relative_to(...)`.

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
