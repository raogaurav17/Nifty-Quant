"""AlphaModel interface and ComposedStrategy adapter decoupling alpha from portfolio sizing."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from nifty_quant.domain.portfolio.base import PortfolioConstructor


class AlphaModel(ABC):
    """Pure cross-sectional signal generator independent of portfolio sizing."""

    DAYS_PER_YEAR: int = 252
    signal_label: str = "SIGNAL SCORE"
    signal_format: str = "percent"
    rank_note: str = "Ranked by strategy signal score."
    require_positive_signal: bool = False

    @property
    @abstractmethod
    def min_history_days(self) -> int:
        """Minimum price bars required before generating valid signals."""
        raise NotImplementedError

    @abstractmethod
    def compute_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> dict[str, float]:
        """Compute raw selection signal scores for all eligible symbols as of a date."""
        raise NotImplementedError


def compose_strategy(
    alpha: AlphaModel,
    portfolio: PortfolioConstructor,
) -> "ComposedStrategy":
    """Convenience helper wrapping an AlphaModel and PortfolioConstructor as a Strategy."""
    return ComposedStrategy(alpha=alpha, portfolio=portfolio)


from nifty_quant.domain.strategies.base import Strategy  # noqa: E402


class ComposedStrategy(Strategy):
    """Strategy adapter composing an AlphaModel with a pluggable PortfolioConstructor."""

    def __init__(
        self,
        alpha: AlphaModel,
        portfolio: PortfolioConstructor,
    ) -> None:
        self.alpha = alpha
        self.portfolio = portfolio
        self.signal_label = getattr(alpha, "signal_label", "SIGNAL SCORE")
        self.signal_format = getattr(alpha, "signal_format", "percent")
        self.rank_note = getattr(alpha, "rank_note", "Ranked by strategy signal score.")
        self.require_positive_signal = bool(getattr(alpha, "require_positive_signal", False))

    @property
    def top_k(self) -> int:
        return self.portfolio.top_k

    @property
    def min_history_days(self) -> int:
        return max(self.alpha.min_history_days, self.portfolio.vol_lookback_days + 1)

    def compute_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
    ) -> dict[str, float]:
        return self.alpha.compute_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
        )

    def select_and_weight_with_signals(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        prev_weights: pd.Series | None = None,
    ) -> tuple[pd.Series, dict[str, float]]:
        scores = self.alpha.compute_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
        )
        weights = self.portfolio.construct(
            scores=scores,
            daily_returns=daily_returns,
            as_of=as_of,
            universe_columns=prices.columns,
            prev_weights=prev_weights,
            require_positive=self.require_positive_signal,
        )
        return weights, scores

    def select_and_weight(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        as_of: pd.Timestamp,
        prev_weights: pd.Series | None = None,
    ) -> pd.Series:
        weights, _ = self.select_and_weight_with_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
            prev_weights=prev_weights,
        )
        return weights
