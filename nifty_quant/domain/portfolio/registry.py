"""Registry factory for PortfolioConstructor implementations."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from nifty_quant.domain.portfolio.base import PortfolioConstructor

PortfolioClass = TypeVar("PortfolioClass", bound=type[PortfolioConstructor])

_PORTFOLIO_REGISTRY: dict[str, type[PortfolioConstructor]] = {}
_PORTFOLIO_ALIASES: dict[str, str] = {}


def register_portfolio(
    name: str,
    aliases: tuple[str, ...] = (),
) -> Callable[[PortfolioClass], PortfolioClass]:
    """Class decorator registering a PortfolioConstructor under ``name``."""

    def _decorator(cls: PortfolioClass) -> PortfolioClass:
        cls.method_name = name
        _PORTFOLIO_REGISTRY[name] = cls
        for alias in aliases:
            _PORTFOLIO_ALIASES[alias] = name
        return cls

    return _decorator


def _register_defaults() -> None:
    """Ensure all built-in portfolio constructors are imported and registered."""
    import nifty_quant.domain.portfolio.constructors  # noqa: F401


def canonical_portfolio_name(name: str) -> str:
    """Resolve an alias (e.g. 'inverse_volatility') to its canonical registry name."""
    _register_defaults()
    key = str(name).strip()
    return _PORTFOLIO_ALIASES.get(key, key)


def get_portfolio_class(name: str) -> type[PortfolioConstructor]:
    """Retrieve a registered PortfolioConstructor class by canonical name or alias."""
    canonical = canonical_portfolio_name(name)
    cls = _PORTFOLIO_REGISTRY.get(canonical)
    if cls is None:
        raise ValueError(
            f"Unknown portfolio constructor '{name}'. "
            f"Available portfolios: {sorted(_PORTFOLIO_REGISTRY)}"
        )
    return cls


def build_portfolio(cfg: dict[str, Any]) -> PortfolioConstructor:
    """Instantiate a PortfolioConstructor from a Hydra/dict configuration."""
    method = cfg.get("method") or cfg.get("name") or "inverse_vol"
    cls = get_portfolio_class(str(method))
    kwargs = {
        k: v
        for k, v in cfg.items()
        if k not in ("method", "name") and not (k == "temperature" and v is None)
    }
    return cls(**kwargs)


def available_portfolios() -> list[str]:
    """Return sorted canonical names of all registered portfolio constructors."""
    _register_defaults()
    return sorted(_PORTFOLIO_REGISTRY.keys())
