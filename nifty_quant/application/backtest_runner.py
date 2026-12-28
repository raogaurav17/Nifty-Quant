"""Application service for running backtests and constructing snapshots."""

from __future__ import annotations

from dataclasses import dataclass, replace as dataclass_replace
from datetime import date, timedelta
import logging
import os
from pathlib import Path
import threading
from typing import Any, Callable

from omegaconf import DictConfig, OmegaConf
import pandas as pd

from nifty_quant.domain.backtest.engine import BacktestEngine
from nifty_quant.domain.benchmarks import (
    build_equal_weight_benchmark,
    load_ticker_benchmark,
)
from nifty_quant.domain.diagnostics import (
    BacktestDiagnostics,
    build_backtest_diagnostics,
)
from nifty_quant.domain.metrics import PerformanceMetrics, calculate_metrics
from nifty_quant.domain.models import BacktestResult, DataAudit
from nifty_quant.domain.signals import DEFAULT_HORIZONS, SignalAnalyzer, SignalDiagnostics
from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.strategies.registry import (
    PORTFOLIO_SIZING_KEYS,
    build_composed_strategy,
)
from nifty_quant.domain.universe.factory import build_universe
from nifty_quant.infrastructure.data.cached_price_repository import CachedPriceRepository
from nifty_quant.infrastructure.data.manual_price_repository import (
    DEFAULT_MANUAL_PRICES_DIR,
    ManualPriceRepository,
    build_upstream_price_repository,
)
from nifty_quant.infrastructure.execution.india_equities import IndiaEquitiesExecutionModel
from nifty_quant.interfaces.price_repository import PriceRepository
from nifty_quant.interfaces.universe_provider import UniverseProvider

logger = logging.getLogger(__name__)
_HYDRA_LOCK = threading.RLock()


@dataclass(frozen=True)
class BacktestSnapshot:
    """Immutable view model snapshot containing backtest outputs, metrics, diagnostics, and chart data."""

    config: dict[str, Any]
    result: BacktestResult
    metrics: PerformanceMetrics
    chart_path: str
    chart_points: list[dict[str, float | str]]
    chart_min: float
    chart_max: float
    holdings: list[dict[str, Any]]
    recent_trades: list[dict[str, Any]]
    start_date: date
    end_date: date | None
    initial_capital: float
    symbols: list[str]
    forecasts: dict[str, float]
    strategy: Strategy | None = None
    universe: UniverseProvider | None = None
    data_audit: DataAudit | None = None
    signal_diagnostics: SignalDiagnostics | None = None
    diagnostics: BacktestDiagnostics | None = None


def _parse_date(value: str | None) -> date | None:
    """Parse an ISO date string or return None."""
    if value is None:
        return None
    return date.fromisoformat(str(value))


def _normalize_legacy_overrides(overrides: list[str] | None) -> list[str]:
    """Translate legacy ``strategy.<sizing_key>=val`` overrides to ``portfolio.<sizing_key>=val``."""
    if not overrides:
        return []

    normalized: list[str] = []
    for item in overrides:
        if "=" not in item:
            normalized.append(item)
            continue
        raw_key, value = item.split("=", 1)
        prefix = raw_key.lstrip("+~")
        if prefix.startswith("strategy."):
            subkey = prefix.split(".", 1)[1]
            if subkey in PORTFOLIO_SIZING_KEYS:
                logger.warning(
                    "Legacy override '%s' is deprecated; redirecting to 'portfolio.%s=%s'.",
                    item,
                    subkey,
                    value,
                )
                normalized.append(f"portfolio.{subkey}={value}")
                continue
        normalized.append(item)
    return normalized


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """Load and compose the Hydra configuration programmatically (thread-safe)."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    config_dir = str(Path(__file__).resolve().parents[2] / "conf")
    clean_overrides = _normalize_legacy_overrides(overrides)

    with _HYDRA_LOCK:
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="config", overrides=clean_overrides)
        return cfg


def _build_chart_path(equity_curve: pd.Series) -> tuple[str, float, float]:
    """Generate SVG path definition for the equity curve visualization."""
    if equity_curve.empty:
        return "", 0.0, 0.0

    sampled = equity_curve.iloc[:: max(len(equity_curve) // 120, 1)]
    if sampled.index[-1] != equity_curve.index[-1]:
        sampled = pd.concat([sampled, equity_curve.iloc[[-1]]])

    width = 1200.0
    height = 360.0
    padding = 28.0
    values = sampled.astype(float).tolist()
    low = min(values)
    high = max(values)
    span = max(high - low, 1e-9)
    step_x = (width - 2 * padding) / max(len(values) - 1, 1)

    points: list[str] = []
    for index, value in enumerate(values):
        x = padding + step_x * index
        normalized = (value - low) / span
        y = height - padding - normalized * (height - 2 * padding)
        points.append(f"{x:.1f},{y:.1f}")

    return f"M {points[0]}" + " " + " ".join(f"L {point}" for point in points[1:]), low, high


def _build_chart_points(equity_curve: pd.Series) -> list[dict[str, float | str]]:
    """Return sampled, date-stamped equity values for chart hover interactions."""
    if equity_curve.empty:
        return []

    sampled = equity_curve.iloc[:: max(len(equity_curve) // 120, 1)]
    if sampled.index[-1] != equity_curve.index[-1]:
        sampled = pd.concat([sampled, equity_curve.iloc[[-1]]])
    return [
        {"date": str(index.date()), "value": float(value)}
        for index, value in sampled.items()
    ]


def _build_holdings(result: BacktestResult) -> list[dict[str, Any]]:
    """Extract all active latest portfolio holdings sorted by weight descending."""
    if not result.weights:
        return []

    latest_date = max(result.weights)
    latest_weights = result.weights[latest_date].sort_values(ascending=False)
    holdings = []
    for symbol, weight in latest_weights.items():
        if float(weight) <= 1e-9:
            continue
        holdings.append(
            {
                "symbol": symbol,
                "weight": float(weight),
                "percent": float(weight) * 100.0,
            }
        )
    return holdings


def _build_recent_trades(result: BacktestResult) -> list[dict[str, Any]]:
    """Extract recent rebalance trade events with non-zero turnover."""
    if result.trades.empty:
        return []

    # Filter for actual rebalance events (turnover > 0)
    rebalance_trades = result.trades[result.trades["turnover"] > 0.0]
    if rebalance_trades.empty:
        rebalance_trades = result.trades

    trades = rebalance_trades.tail(8).reset_index()
    date_column = trades.columns[0]
    return [
        {
            "date": row[date_column].strftime("%Y-%m-%d") if hasattr(row[date_column], "strftime") else str(row[date_column]),
            "turnover": float(row["turnover"]),
        }
        for _, row in trades.iterrows()
    ]


def execute_backtest_config(
    config: dict[str, Any],
    progress_callback: Callable[[float, str], None] | None = None,
    price_repo_override: PriceRepository | None = None,
) -> BacktestSnapshot:
    """Execute the complete backtest, signal diagnostics, and benchmark pipeline from a plain dict config."""
    data_cfg = config.get("data", {})
    universe_cfg = config.get("universe", {})
    provider = str(data_cfg.get("provider", "yahoo"))
    strategy_cfg = config.get("strategy", {})
    portfolio_cfg = config.get("portfolio") or {}

    if price_repo_override is None and provider != "yahoo":
        raise ValueError(f"Unsupported data provider: {provider}")

    universe = build_universe(universe_cfg)

    execution_cfg = config.get("execution", {})
    execution_model = IndiaEquitiesExecutionModel(
        brokerage_rate=float(execution_cfg.get("brokerage_cost", 0.0003)),
        slippage_rate=float(execution_cfg.get("slippage", 0.0005)),
    )

    if progress_callback:
        progress_callback(0.12, f"Initializing strategy [{strategy_cfg.get('name', 'multi_factor')}]...")

    strategy = build_composed_strategy(strategy_cfg=strategy_cfg, portfolio_cfg=portfolio_cfg)

    backtest_cfg = config.get("backtest", {})
    rebalance_every = int(backtest_cfg.get("rebalance_every", 21))
    execution_timing = str(backtest_cfg.get("execution_timing", "close"))

    if price_repo_override is not None:
        price_repo = price_repo_override
    else:
        unavailable_symbols = getattr(universe, "unavailable_symbols", None)
        raw_price_repo = build_upstream_price_repository(
            symbol_aliases=getattr(universe, "symbol_aliases", None),
            unavailable_symbols=unavailable_symbols,
        )
        use_cache = bool(data_cfg.get("use_cache", True))
        if use_cache:
            cache_dir = str(data_cfg.get("cache_dir", "data/cache"))
            if os.environ.get("VERCEL") and not Path(cache_dir).is_absolute():
                cache_dir = "/tmp/cache_data"
            force_refresh = bool(data_cfg.get("force_refresh", False))
            price_repo = CachedPriceRepository(
                upstream=raw_price_repo,
                cache_dir=cache_dir,
                force_refresh=force_refresh,
                unavailable_symbols=unavailable_symbols,
            )
        else:
            price_repo = raw_price_repo
        price_repo = ManualPriceRepository(
            upstream=price_repo,
            manual_dir=str(data_cfg.get("manual_prices_dir", DEFAULT_MANUAL_PRICES_DIR)),
        )

    metrics_cfg = config.get("metrics") or {}
    risk_free_rate = float(metrics_cfg.get("risk_free_rate", 0.065))
    annualization_factor = int(metrics_cfg.get("annualization_factor", 252))

    engine = BacktestEngine(
        price_repo=price_repo,
        execution_model=execution_model,
        strategy=strategy,
        rebalance_every=rebalance_every,
        execution_timing=execution_timing,
        cash_return_rate=risk_free_rate,
        annualization_factor=annualization_factor,
    )

    start_date = _parse_date(backtest_cfg["start_date"])
    if start_date is None:
        raise ValueError("backtest.start_date must be set")

    today = date.today()
    if start_date > today:
        raise ValueError(f"Start date ({start_date}) cannot be in the future. Today is {today}.")

    end_date = _parse_date(backtest_cfg.get("end_date"))
    if end_date is not None and end_date < start_date:
        raise ValueError(f"End date ({end_date}) cannot precede start date ({start_date}).")

    initial_capital = float(backtest_cfg["initial_capital"])
    if initial_capital <= 0.0:
        raise ValueError(f"Initial capital must be positive, got {initial_capital}.")

    warmup_calendar_days = max(60, int(strategy.min_history_days * 1.65) + 45)
    fetch_start = start_date - timedelta(days=warmup_calendar_days)

    fetch_symbols = universe.get_all_symbols(start_date=fetch_start, end_date=end_date)
    if not fetch_symbols:
        raise ValueError("Universe provider resolved no symbols for the backtest period.")

    result = engine.run(
        symbols=universe,
        start_date=fetch_start,
        end_date=end_date,
        initial_capital=initial_capital,
        progress_callback=progress_callback,
        eval_start_date=start_date,
    )

    if result.equity_curve.empty:
        raise RuntimeError("Backtest produced no output. Check symbols/date range/data source.")

    turnover_series = (
        result.trades["turnover"]
        if not result.trades.empty and "turnover" in result.trades.columns
        else None
    )
    metrics = calculate_metrics(
        returns=result.returns,
        equity_curve=result.equity_curve,
        risk_free_rate=risk_free_rate,
        annualization_factor=annualization_factor,
        initial_capital=initial_capital,
        turnover=turnover_series,
    )

    if progress_callback:
        progress_callback(0.94, "Computing signal diagnostics and benchmark attribution...")

    # 1. Embedded Signal Diagnostics on rebalance signal_panel
    signal_diagnostics: SignalDiagnostics | None = None
    if not result.signal_panel.empty and not result.prices_eval.empty:
        analyzer = SignalAnalyzer(annualization_factor=annualization_factor)
        signal_diagnostics = analyzer.analyze_panel(
            signal_panel=result.signal_panel,
            prices=result.prices_eval,
            signal_name=str(strategy_cfg.get("name", "signal")),
            primary_horizon=rebalance_every,
            horizons=DEFAULT_HORIZONS,
            n_quantiles=5,
        )

    # 2. Dual Benchmarks: always build Dynamic Equal-Weight NIFTY 50 + configured market ticker
    eval_dates = result.returns.index
    audit = result.data_audit
    ew_benchmark = build_equal_weight_benchmark(
        prices=result.prices_eval,
        universe=universe,
        eval_dates=eval_dates,
        initial_capital=initial_capital,
        rebalance_every=rebalance_every,
        risk_free_rate=risk_free_rate,
        annualization_factor=annualization_factor,
    )

    benchmark_cfg = config.get("benchmark") or {
        "name": "niftybees",
        "ticker": "NIFTYBEES.NS",
        "label": "NIFTY 50 TRI Proxy (NIFTYBEES)",
    }
    bm_name = str(benchmark_cfg.get("name", "equal_weight"))
    bm_ticker = benchmark_cfg.get("ticker")
    bm_label = str(benchmark_cfg.get("label", bm_name))

    primary_benchmark = ew_benchmark
    if bm_ticker:
        loaded_bm = load_ticker_benchmark(
            price_repo=price_repo,
            ticker=str(bm_ticker),
            start_date=eval_dates[0].date(),
            end_date=end_date,
            eval_dates=eval_dates,
            initial_capital=initial_capital,
            name=bm_name,
            label=bm_label,
            risk_free_rate=risk_free_rate,
            annualization_factor=annualization_factor,
        )
        if loaded_bm is not None:
            primary_benchmark = loaded_bm
            if loaded_bm.warnings and audit is not None:
                audit = dataclass_replace(audit, warnings=(*audit.warnings, *loaded_bm.warnings))
        else:
            fallback_msg = (
                f"Benchmark ticker '{bm_ticker}' returned no data; "
                "falling back to NIFTY 50 Dynamic Equal-Weight as primary benchmark."
            )
            logger.warning(fallback_msg)
            if audit is not None:
                audit = dataclass_replace(audit, warnings=(*audit.warnings, fallback_msg))

    # 3. Deep Diagnostics (Active/Tail/Drawdowns/Rolling/Heatmap/Attribution)
    weights_df = (
        pd.DataFrame.from_dict(result.weights, orient="index").sort_index()
        if result.weights
        else pd.DataFrame(index=eval_dates)
    )
    diagnostics = build_backtest_diagnostics(
        net_returns=result.returns,
        gross_returns=result.gross_returns,
        equity_curve=result.equity_curve,
        weights_df=weights_df,
        strategy_total_return=metrics.total_return,
        strategy_annual_return=metrics.annual_return,
        primary_benchmark=primary_benchmark,
        equal_weight_benchmark=ew_benchmark,
        initial_capital=initial_capital,
        risk_free_rate=risk_free_rate,
        annualization_factor=annualization_factor,
    )

    chart_path, chart_min, chart_max = _build_chart_path(result.equity_curve)

    return BacktestSnapshot(
        config=config,
        result=result,
        metrics=metrics,
        chart_path=chart_path,
        chart_points=_build_chart_points(result.equity_curve),
        chart_min=chart_min,
        chart_max=chart_max,
        holdings=_build_holdings(result),
        recent_trades=_build_recent_trades(result),
        start_date=start_date,
        end_date=end_date,
        initial_capital=initial_capital,
        symbols=list(fetch_symbols),
        forecasts=result.forecasts,
        strategy=strategy,
        universe=universe,
        data_audit=audit,
        signal_diagnostics=signal_diagnostics,
        diagnostics=diagnostics,
    )


def build_backtest_snapshot(
    cfg: DictConfig | list[str] | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> BacktestSnapshot:
    """Run the backtest pipeline from a Hydra DictConfig or override list."""
    if progress_callback:
        progress_callback(0.05, "Loading configuration & parameters...")

    if not isinstance(cfg, DictConfig):
        cfg = load_config(cfg)

    config: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    return execute_backtest_config(config=config, progress_callback=progress_callback)
