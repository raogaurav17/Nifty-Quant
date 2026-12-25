"""Library-first Hydra-free Python research API for notebooks, scripts, and standalone signal analysis."""

from __future__ import annotations

from datetime import date, timedelta
import inspect
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd

from nifty_quant.application.backtest_runner import BacktestSnapshot, execute_backtest_config
from nifty_quant.domain.backtest.engine import BacktestEngine
from nifty_quant.domain.signals import (
    DEFAULT_HORIZONS,
    SignalAnalyzer,
    SignalComparisonResult,
    SignalDiagnostics,
)
from nifty_quant.domain.strategies.alpha import AlphaModel
from nifty_quant.domain.strategies.registry import available_strategies, build_alpha
from nifty_quant.domain.universe.factory import build_universe
from nifty_quant.infrastructure.data.cached_price_repository import CachedPriceRepository
from nifty_quant.infrastructure.data.yahoo_price_repository import YahooPriceRepository
from nifty_quant.infrastructure.execution.india_equities import IndiaEquitiesExecutionModel
from nifty_quant.interfaces.price_repository import PriceRepository

_BENCHMARK_PRESETS: dict[str, dict[str, Any]] = {
    "niftybees": {
        "name": "niftybees",
        "ticker": "NIFTYBEES.NS",
        "label": "NIFTY 50 TRI Proxy (NIFTYBEES)",
    },
    "nifty50_pr": {
        "name": "nifty50_pr",
        "ticker": "^NSEI",
        "label": "NIFTY 50 Price Return (^NSEI)",
    },
    "equal_weight": {
        "name": "equal_weight",
        "ticker": None,
        "label": "NIFTY 50 Dynamic Equal-Weight",
    },
}


def _to_date(val: date | str | None) -> date | None:
    if val is None:
        return None
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val))


def _resolve_price_repo(
    use_cache: bool,
    cache_dir: str,
    force_refresh: bool,
    price_repo: PriceRepository | None,
    symbol_aliases: dict[str, str] | None = None,
) -> PriceRepository:
    if price_repo is not None:
        return price_repo
    if symbol_aliases and "symbol_aliases" in inspect.signature(YahooPriceRepository.__init__).parameters:
        upstream = YahooPriceRepository(symbol_aliases=symbol_aliases)
    else:
        upstream = YahooPriceRepository()
    if not use_cache:
        return upstream
    resolved_dir = cache_dir
    if os.environ.get("VERCEL") and not Path(resolved_dir).is_absolute():
        resolved_dir = "/tmp/cache_data"
    return CachedPriceRepository(
        upstream=upstream,
        cache_dir=resolved_dir,
        force_refresh=force_refresh,
    )


def run_backtest(
    strategy: str = "multi_factor",
    portfolio: str = "inverse_vol",
    benchmark: str = "niftybees",
    start_date: date | str = "2022-01-01",
    end_date: date | str | None = None,
    initial_capital: float = 1_000_000.0,
    rebalance_every: int = 21,
    execution_timing: str = "close",
    risk_free_rate: float = 0.065,
    annualization_factor: int = 252,
    brokerage_cost: float = 0.0003,
    slippage: float = 0.0005,
    strategy_params: dict[str, Any] | None = None,
    portfolio_params: dict[str, Any] | None = None,
    universe: str = "nifty50",
    timeline_file: str = "conf/universe/nifty50_timeline.json",
    use_cache: bool = True,
    cache_dir: str = "data/cache",
    force_refresh: bool = False,
    price_repo: PriceRepository | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> BacktestSnapshot:
    """Run a complete backtest directly from Python without mutating global Hydra state."""
    start_dt = _to_date(start_date)
    end_dt = _to_date(end_date)
    if start_dt is None:
        raise ValueError("start_date must be provided")

    strat_cfg: dict[str, Any] = {"name": strategy, **(strategy_params or {})}
    port_cfg: dict[str, Any] = {"method": portfolio, **(portfolio_params or {})}

    if benchmark in _BENCHMARK_PRESETS:
        bench_cfg = dict(_BENCHMARK_PRESETS[benchmark])
    else:
        bench_cfg = {"name": benchmark, "ticker": benchmark, "label": benchmark}

    config: dict[str, Any] = {
        "universe": {"name": universe, "timeline_file": timeline_file},
        "data": {
            "provider": "yahoo",
            "adjusted_prices": True,
            "use_cache": use_cache,
            "cache_dir": cache_dir,
            "force_refresh": force_refresh,
        },
        "strategy": strat_cfg,
        "portfolio": port_cfg,
        "benchmark": bench_cfg,
        "execution": {
            "brokerage_cost": brokerage_cost,
            "slippage": slippage,
        },
        "backtest": {
            "frequency": "monthly",
            "start_date": start_dt.isoformat(),
            "end_date": end_dt.isoformat() if end_dt is not None else None,
            "initial_capital": float(initial_capital),
            "rebalance_every": int(rebalance_every),
            "execution_timing": execution_timing,
        },
        "metrics": {
            "risk_free_rate": float(risk_free_rate),
            "annualization_factor": int(annualization_factor),
        },
    }
    return execute_backtest_config(
        config=config,
        progress_callback=progress_callback,
        price_repo_override=price_repo,
    )


def _load_aligned_for_signals(
    alphas: dict[str, AlphaModel],
    start_dt: date,
    end_dt: date | None,
    universe_name: str,
    timeline_file: str,
    use_cache: bool,
    cache_dir: str,
    force_refresh: bool,
    price_repo: PriceRepository | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex, Any]:
    universe = build_universe({"name": universe_name, "timeline_file": timeline_file})
    repo = _resolve_price_repo(
        use_cache=use_cache,
        cache_dir=cache_dir,
        force_refresh=force_refresh,
        price_repo=price_repo,
        symbol_aliases=getattr(universe, "symbol_aliases", None),
    )
    max_history = max((a.min_history_days for a in alphas.values()), default=60)
    warmup_days = max(60, int(max_history * 1.65) + 45)
    fetch_start = start_dt - timedelta(days=warmup_days)

    query_symbols = universe.get_all_symbols(start_date=fetch_start, end_date=end_dt)
    price_data = repo.get_prices(symbols=query_symbols, start_date=fetch_start, end_date=end_dt)

    helper_engine = BacktestEngine(price_repo=repo, execution_model=IndiaEquitiesExecutionModel())
    prices, _, _, _ = helper_engine._align_market_data(price_data)
    if prices.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DatetimeIndex([]), universe

    daily_returns = prices.pct_change(fill_method=None).dropna(how="all")
    eval_dates = daily_returns.index[daily_returns.index.date >= start_dt]
    if end_dt is not None:
        eval_dates = eval_dates[eval_dates.date <= end_dt]
    return prices, daily_returns, eval_dates, universe


def analyze_signal(
    strategy: str = "multi_factor",
    start_date: date | str = "2022-01-01",
    end_date: date | str | None = None,
    sample_every: int = 21,
    primary_horizon: int = 21,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    n_quantiles: int = 5,
    strategy_params: dict[str, Any] | None = None,
    universe: str = "nifty50",
    timeline_file: str = "conf/universe/nifty50_timeline.json",
    use_cache: bool = True,
    cache_dir: str = "data/cache",
    force_refresh: bool = False,
    price_repo: PriceRepository | None = None,
) -> SignalDiagnostics:
    """Evaluate a single alpha signal's IC decay, quintiles, and autocorrelation without portfolio simulation."""
    start_dt = _to_date(start_date)
    end_dt = _to_date(end_date)
    if start_dt is None:
        raise ValueError("start_date must be provided")

    alpha = build_alpha({"name": strategy, **(strategy_params or {})})
    prices, daily_returns, eval_dates, uni = _load_aligned_for_signals(
        alphas={strategy: alpha},
        start_dt=start_dt,
        end_dt=end_dt,
        universe_name=universe,
        timeline_file=timeline_file,
        use_cache=use_cache,
        cache_dir=cache_dir,
        force_refresh=force_refresh,
        price_repo=price_repo,
    )
    analyzer = SignalAnalyzer()
    panel = analyzer.build_signal_panel(
        alpha=alpha,
        prices=prices,
        daily_returns=daily_returns,
        universe=uni,
        eval_dates=eval_dates,
        sample_every=sample_every,
    )
    return analyzer.analyze_panel(
        signal_panel=panel,
        prices=prices,
        signal_name=strategy,
        primary_horizon=primary_horizon,
        horizons=horizons,
        n_quantiles=n_quantiles,
    )


def compare_signals(
    strategies: Sequence[str] | None = None,
    start_date: date | str = "2022-01-01",
    end_date: date | str | None = None,
    sample_every: int = 21,
    primary_horizon: int = 21,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    n_quantiles: int = 5,
    strategy_params_map: dict[str, dict[str, Any]] | None = None,
    universe: str = "nifty50",
    timeline_file: str = "conf/universe/nifty50_timeline.json",
    use_cache: bool = True,
    cache_dir: str = "data/cache",
    force_refresh: bool = False,
    price_repo: PriceRepository | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> SignalComparisonResult:
    """Evaluate and correlate multiple alpha signals over identical dates and active constituents."""
    start_dt = _to_date(start_date)
    end_dt = _to_date(end_date)
    if start_dt is None:
        raise ValueError("start_date must be provided")

    selected_names = list(strategies) if strategies else available_strategies()
    params_map = strategy_params_map or {}
    alphas: dict[str, AlphaModel] = {
        name: build_alpha({"name": name, **params_map.get(name, {})})
        for name in selected_names
    }

    if progress_callback:
        progress_callback(0.15, "Loading market prices for cross-signal comparison...")

    prices, daily_returns, eval_dates, uni = _load_aligned_for_signals(
        alphas=alphas,
        start_dt=start_dt,
        end_dt=end_dt,
        universe_name=universe,
        timeline_file=timeline_file,
        use_cache=use_cache,
        cache_dir=cache_dir,
        force_refresh=force_refresh,
        price_repo=price_repo,
    )

    if progress_callback:
        progress_callback(0.55, f"Analyzing {len(alphas)} alpha signals and rank correlations...")

    analyzer = SignalAnalyzer()
    result = analyzer.compare_alphas(
        alphas=alphas,
        prices=prices,
        daily_returns=daily_returns,
        universe=uni,
        eval_dates=eval_dates,
        sample_every=sample_every,
        primary_horizon=primary_horizon,
        horizons=horizons,
        n_quantiles=n_quantiles,
    )

    if progress_callback:
        progress_callback(0.95, "Finalizing cross-signal comparison report...")

    return result
