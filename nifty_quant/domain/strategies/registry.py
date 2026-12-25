"""Strategy registry factory and AlphaModel + PortfolioConstructor composer."""

from __future__ import annotations

import logging
from typing import Any, Callable, TypeVar

from nifty_quant.domain.portfolio.registry import build_portfolio
from nifty_quant.domain.strategies.alpha import AlphaModel, ComposedStrategy
from nifty_quant.domain.strategies.base import Strategy

logger = logging.getLogger(__name__)

StrategyClass = TypeVar("StrategyClass", bound=type[Strategy])

_REGISTRY: dict[str, type[Strategy]] = {}

PORTFOLIO_SIZING_KEYS: frozenset[str] = frozenset(
    {
        "top_k",
        "buffer_k",
        "min_trade_delta",
        "vol_lookback_days",
        "max_weight",
        "cash_buffer",
        "target_annual_vol",
        "cov_estimator",
        "temperature",
    }
)


def register(name: str) -> Callable[[StrategyClass], StrategyClass]:
    """Class decorator that registers a Strategy subclass under ``name``.

    Args:
        name: Unique string identifier for the strategy.

    Returns:
        Decorator function returning the registered strategy class.
    """
    def _decorator(cls: StrategyClass) -> StrategyClass:
        _REGISTRY[name] = cls
        return cls

    return _decorator


def _register_defaults() -> None:
    """Ensure all default strategies are imported and registered."""
    import nifty_quant.domain.strategies.arima  # noqa: F401
    import nifty_quant.domain.strategies.low_vol  # noqa: F401
    import nifty_quant.domain.strategies.mean_reversion  # noqa: F401
    import nifty_quant.domain.strategies.momentum_12_1  # noqa: F401
    import nifty_quant.domain.strategies.multi_factor  # noqa: F401


def get_strategy_class(name: str) -> type[Strategy]:
    """Retrieve a registered strategy class by name."""
    _register_defaults()
    cls = _REGISTRY.get(str(name))
    if cls is None:
        raise ValueError(
            f"Unknown strategy '{name}'. "
            f"Available strategies: {sorted(_REGISTRY)}"
        )
    return cls


def build_strategy(cfg: dict[str, Any]) -> Strategy:
    """Instantiate a standalone Strategy from a configuration dictionary."""
    name = cfg.get("name")
    if not name:
        _register_defaults()
        raise ValueError(
            "Strategy config must contain a 'name' key. "
            f"Available strategies: {sorted(_REGISTRY)}"
        )

    cls = get_strategy_class(str(name))
    kwargs = {k: v for k, v in cfg.items() if k != "name" and v is not None}
    return cls(**kwargs)


def build_alpha(cfg: dict[str, Any]) -> AlphaModel:
    """Instantiate an AlphaModel (signal-only) from a strategy configuration dictionary."""
    name = cfg.get("name")
    if not name:
        _register_defaults()
        raise ValueError(
            "Strategy config must contain a 'name' key. "
            f"Available strategies: {sorted(_REGISTRY)}"
        )
    cls = get_strategy_class(str(name))
    alpha_kwargs = {
        k: v
        for k, v in cfg.items()
        if k != "name" and k not in PORTFOLIO_SIZING_KEYS and v is not None
    }
    return cls(**alpha_kwargs)  # type: ignore[return-value]


def build_composed_strategy(
    strategy_cfg: dict[str, Any],
    portfolio_cfg: dict[str, Any] | None = None,
) -> Strategy:
    """Compose an AlphaModel from ``strategy_cfg`` with a PortfolioConstructor from ``portfolio_cfg``.

    Any legacy sizing keys present in ``strategy_cfg`` are merged onto ``portfolio_cfg``
    with a deprecation warning so existing overrides keep working seamlessly.
    """
    if not portfolio_cfg:
        return build_strategy(strategy_cfg)

    merged_portfolio = dict(portfolio_cfg)
    legacy_keys = [
        k for k in strategy_cfg
        if k in PORTFOLIO_SIZING_KEYS and strategy_cfg[k] is not None
    ]
    if legacy_keys:
        logger.warning(
            "Deprecated sizing key(s) %s passed under strategy config; "
            "prefer setting them under conf/portfolio/ (portfolio.*).",
            legacy_keys,
        )
        for k in legacy_keys:
            merged_portfolio[k] = strategy_cfg[k]

    alpha = build_alpha(strategy_cfg)
    portfolio = build_portfolio(merged_portfolio)
    return ComposedStrategy(alpha=alpha, portfolio=portfolio)


def available_strategies() -> list[str]:
    """Return the list of all registered strategy names."""
    _register_defaults()
    return sorted(_REGISTRY.keys())

