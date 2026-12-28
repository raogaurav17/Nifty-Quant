"""Strategy-agnostic backtesting engine with drifting weights and data coverage audits."""

from __future__ import annotations

from datetime import date, timedelta
import logging
from typing import Callable

import numpy as np
import pandas as pd

from nifty_quant.domain.models import BacktestResult, DataAudit
from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.domain.strategies.momentum_12_1 import Momentum12_1Strategy
from nifty_quant.interfaces.execution_model import ExecutionModel
from nifty_quant.interfaces.price_repository import PriceRepository
from nifty_quant.interfaces.universe_provider import UniverseProvider

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Drives the event loop and delegates signals and allocations to the Strategy."""

    def __init__(
        self,
        price_repo: PriceRepository,
        execution_model: ExecutionModel,
        strategy: Strategy | None = None,
        rebalance_every: int = 21,
        execution_timing: str = "close",
        max_ffill_days: int = 5,
        rebalance_on_reconstitution: bool = True,
        cash_return_rate: float = 0.0,
        annualization_factor: int = 252,
    ) -> None:
        if execution_timing not in ("close", "next_open"):
            raise ValueError(
                f"execution_timing must be 'close' or 'next_open', got {execution_timing!r}"
            )
        if rebalance_every < 1:
            raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every}")
        if cash_return_rate < 0.0:
            raise ValueError(f"cash_return_rate must be >= 0, got {cash_return_rate}")
        if annualization_factor < 1:
            raise ValueError(f"annualization_factor must be >= 1, got {annualization_factor}")
        self.price_repo = price_repo
        self.execution_model = execution_model
        self.strategy = strategy if strategy is not None else Momentum12_1Strategy()
        self.rebalance_every = rebalance_every
        self.execution_timing = execution_timing
        self.max_ffill_days = max_ffill_days
        self.rebalance_on_reconstitution = rebalance_on_reconstitution
        self.cash_return_rate = float(cash_return_rate)
        self.annualization_factor = int(annualization_factor)

    def run(
        self,
        symbols: UniverseProvider,
        start_date: date,
        end_date: date | None,
        initial_capital: float,
        progress_callback: Callable[[float, str], None] | None = None,
        eval_start_date: date | None = None,
    ) -> BacktestResult:
        """Run backtest simulation over historical data.

        Args:
            symbols: UniverseProvider defining the time-aware constituent universe.
            start_date: Start date for price fetching (may include pre-evaluation warmup).
            end_date: Optional end date for the backtest period.
            initial_capital: Starting portfolio value in currency units.
            progress_callback: Optional callback reporting progress (0.0 to 1.0) and status.
            eval_start_date: Optional evaluation start date. When provided, data prior to
                ``eval_start_date`` is used strictly for indicator warmup and excluded from
                the returned equity curve, returns, trades, and metrics.

        Returns:
            BacktestResult with equity curve, returns, drifted weights, trades, forecasts,
            and DataAudit diagnostics.
        """
        universe_provider: UniverseProvider = symbols
        requested_eval_start = eval_start_date if eval_start_date is not None else start_date

        if progress_callback:
            progress_callback(0.20, "Fetching historical market data...")

        query_symbols = universe_provider.get_all_symbols(
            start_date=start_date,
            end_date=end_date,
        )
        eval_expected_symbols = universe_provider.get_all_symbols(
            start_date=requested_eval_start,
            end_date=end_date,
        )

        price_data = self.price_repo.get_prices(
            symbols=query_symbols,
            start_date=start_date,
            end_date=end_date,
        )

        if progress_callback:
            progress_callback(0.35, "Aligning price matrix and running data audit...")

        prices, adj_opens, dropped_symbols, stale_price_fills = self._align_market_data(
            price_data=price_data,
            include_opens=(self.execution_timing == "next_open"),
        )

        audit_warnings: list[str] = []
        timeline_earliest = universe_provider.earliest_verified_date
        pre_timeline_warning = bool(
            timeline_earliest is not None and requested_eval_start < timeline_earliest
        )
        if pre_timeline_warning:
            msg = (
                f"Requested start date ({requested_eval_start}) precedes the earliest verified "
                f"index reconstitution ({timeline_earliest}); pre-{timeline_earliest} constituents "
                "are projected backward and may contain survivorship bias."
            )
            audit_warnings.append(msg)
            logger.warning(msg)

        eval_expected_set = set(eval_expected_symbols)
        loaded_symbols = sorted(s for s in eval_expected_symbols if s in prices.columns)
        missing_symbols = sorted(s for s in eval_expected_symbols if s not in price_data or price_data[s].empty)
        eval_dropped = sorted(s for s in dropped_symbols if s in eval_expected_set)
        if missing_symbols:
            known_unavailable = getattr(universe_provider, "unavailable_symbols", {}) or {}
            known = [s for s in missing_symbols if s in known_unavailable]
            unknown = [s for s in missing_symbols if s not in known_unavailable]
            if known:
                details = "; ".join(f"{s} ({known_unavailable[s]})" for s in known)
                msg = (
                    f"{len(known)} historical constituent(s) have no available price history and were "
                    f"excluded while in the index: {details}. Add data/manual_prices/<SYMBOL>.csv to include them."
                )
                audit_warnings.append(msg)
                logger.info(msg)
        else:
            unknown = []
        if unknown:
            preview = ", ".join(unknown[:8])
            suffix = f" (+{len(unknown) - 8} more)" if len(unknown) > 8 else ""
            msg = (
                f"{len(unknown)} expected constituent(s) returned no market data "
                f"and were excluded: {preview}{suffix}."
            )
            audit_warnings.append(msg)
            logger.warning(msg)

        effective_timing = self.execution_timing
        if effective_timing == "next_open" and adj_opens.empty:
            msg = (
                "execution_timing='next_open' requested, but OHLC open prices are unavailable "
                "from the data source; falling back to close execution."
            )
            audit_warnings.append(msg)
            logger.warning(msg)
            effective_timing = "close"

        if prices.empty:
            empty_audit = DataAudit(
                requested_start=requested_eval_start,
                effective_eval_start=None,
                effective_eval_end=None,
                timeline_earliest_date=timeline_earliest,
                pre_timeline_warning=pre_timeline_warning,
                expected_symbols=tuple(eval_expected_symbols),
                loaded_symbols=(),
                missing_symbols=tuple(missing_symbols),
                dropped_symbols=tuple(eval_dropped),
                stale_price_fills=stale_price_fills,
                execution_timing=effective_timing,
                warnings=tuple(audit_warnings),
            )
            return BacktestResult(
                equity_curve=pd.Series(dtype=float),
                returns=pd.Series(dtype=float),
                weights={},
                trades=pd.DataFrame(columns=["turnover"]),
                forecasts={},
                data_audit=empty_audit,
            )

        # Preserve NaN for non-trading / post-delisting periods instead of fabricating 0.0% returns
        daily_returns = prices.pct_change(fill_method=None).dropna(how="all")
        if eval_start_date is not None:
            eval_dates = daily_returns.index[daily_returns.index.date >= eval_start_date]
        else:
            eval_dates = daily_returns.index

        if len(eval_dates) == 0:
            empty_audit = DataAudit(
                requested_start=requested_eval_start,
                effective_eval_start=None,
                effective_eval_end=None,
                timeline_earliest_date=timeline_earliest,
                pre_timeline_warning=pre_timeline_warning,
                expected_symbols=tuple(eval_expected_symbols),
                loaded_symbols=tuple(loaded_symbols),
                missing_symbols=tuple(missing_symbols),
                dropped_symbols=tuple(eval_dropped),
                stale_price_fills=stale_price_fills,
                execution_timing=effective_timing,
                warnings=tuple(audit_warnings),
            )
            return BacktestResult(
                equity_curve=pd.Series(dtype=float),
                returns=pd.Series(dtype=float),
                weights={},
                trades=pd.DataFrame(columns=["turnover"]),
                forecasts={},
                data_audit=empty_audit,
            )

        if progress_callback:
            progress_callback(0.45, "Simulating strategy rebalances and portfolio drift...")

        if eval_dates[0].date() > requested_eval_start + timedelta(days=10):
            msg = (
                f"Effective evaluation start ({eval_dates[0].date()}) is later than requested "
                f"start ({requested_eval_start}); data appears front-truncated."
            )
            audit_warnings.append(msg)
            logger.warning(msg)

        partial_coverage: list[tuple[str, int, int, float]] = []
        if loaded_symbols and len(eval_dates) > 0:
            eval_valid = prices.loc[eval_dates, loaded_symbols].notna().to_numpy(dtype=bool)
            sym_to_j = {s: j for j, s in enumerate(loaded_symbols)}
            active_counts = np.zeros(len(loaded_symbols), dtype=int)
            valid_counts = np.zeros(len(loaded_symbols), dtype=int)
            for i, dt in enumerate(eval_dates):
                for s in universe_provider.get_constituents(dt):
                    j = sym_to_j.get(s)
                    if j is not None:
                        active_counts[j] += 1
                        if eval_valid[i, j]:
                            valid_counts[j] += 1
            for j, s in enumerate(loaded_symbols):
                act = int(active_counts[j])
                if act > 0:
                    miss = act - int(valid_counts[j])
                    miss_ratio = miss / act
                    if miss_ratio > 0.10:
                        partial_coverage.append((s, miss, act, miss_ratio))
        if partial_coverage:
            preview = ", ".join(
                f"{sym} ({miss}/{act}, {ratio:.0%})"
                for sym, miss, act, ratio in partial_coverage[:8]
            )
            suffix = f" (+{len(partial_coverage) - 8} more)" if len(partial_coverage) > 8 else ""
            msg = (
                f"{len(partial_coverage)} constituent(s) have partial price coverage "
                f"(missing >10% of active eval days): {preview}{suffix}."
            )
            audit_warnings.append(msg)
            logger.warning(msg)

        (
            equity_curve,
            net_returns,
            gross_returns,
            weights_df,
            turnover_series,
            signal_panel,
        ) = self._simulate_portfolio(
            prices=prices,
            adj_opens=adj_opens,
            daily_returns=daily_returns,
            eval_dates=eval_dates,
            universe=universe_provider,
            initial_capital=initial_capital,
            effective_timing=effective_timing,
            progress_callback=progress_callback,
            audit_warnings=audit_warnings,
        )

        if progress_callback:
            progress_callback(0.85, "Computing latest cross-sectional strategy signals...")

        # Compute latest signals across ALL active eligible constituents (not just held names)
        last_dt = eval_dates[-1]
        active_last = universe_provider.get_constituents(last_dt)
        eligible_last = [
            s for s in active_last
            if s in prices.columns and pd.notna(prices.loc[last_dt, s])
        ]
        latest_forecasts = (
            self.strategy.compute_signals(
                prices=prices.loc[:last_dt, eligible_last],
                daily_returns=daily_returns.loc[:last_dt, eligible_last],
                as_of=last_dt,
            )
            if eligible_last
            else {}
        )

        if progress_callback:
            progress_callback(0.92, "Finalizing backtest metrics and data audit...")

        data_audit = DataAudit(
            requested_start=requested_eval_start,
            effective_eval_start=eval_dates[0].date(),
            effective_eval_end=eval_dates[-1].date(),
            timeline_earliest_date=timeline_earliest,
            pre_timeline_warning=pre_timeline_warning,
            expected_symbols=tuple(eval_expected_symbols),
            loaded_symbols=tuple(loaded_symbols),
            missing_symbols=tuple(missing_symbols),
            dropped_symbols=tuple(eval_dropped),
            stale_price_fills=stale_price_fills,
            execution_timing=effective_timing,
            warnings=tuple(audit_warnings),
        )

        trades = turnover_series.to_frame(name="turnover")
        prices_eval = prices.loc[eval_dates].copy()
        return BacktestResult(
            equity_curve=equity_curve,
            returns=net_returns,
            weights={dt: weights_df.loc[dt] for dt in weights_df.index},
            trades=trades,
            forecasts=latest_forecasts,
            data_audit=data_audit,
            signal_panel=signal_panel,
            gross_returns=gross_returns,
            prices_eval=prices_eval,
        )

    def _compute_target_for_date(
        self,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        universe: UniverseProvider,
        sig_dt: pd.Timestamp,
        columns: pd.Index,
        prev_weights: np.ndarray | None = None,
        membership_dt: pd.Timestamp | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Invoke strategy strictly point-in-time on active eligible constituents."""
        active_dt = membership_dt if membership_dt is not None else sig_dt
        active_symbols = universe.get_constituents(active_dt)
        eligible_symbols = [
            s for s in active_symbols
            if s in prices.columns and pd.notna(prices.loc[sig_dt, s])
        ]
        if not eligible_symbols:
            logger.warning(
                "No eligible constituents with valid prices on %s; holding 100%% cash.",
                sig_dt.date() if hasattr(sig_dt, "date") else sig_dt,
            )
            return np.zeros(len(columns), dtype=float), {}

        prices_sub = prices.loc[:sig_dt, eligible_symbols]
        returns_sub = daily_returns.loc[:sig_dt, eligible_symbols]
        prev_series = (
            pd.Series(prev_weights, index=columns, dtype=float)
            if prev_weights is not None
            else None
        )

        w, scores = self.strategy.select_and_weight_with_signals(
            prices=prices_sub,
            daily_returns=returns_sub,
            as_of=sig_dt,
            prev_weights=prev_series,
        )
        aligned = w.reindex(columns, fill_value=0.0).fillna(0.0).clip(lower=0.0)
        return aligned.to_numpy(dtype=float), scores

    def _simulate_portfolio(
        self,
        prices: pd.DataFrame,
        adj_opens: pd.DataFrame,
        daily_returns: pd.DataFrame,
        eval_dates: pd.DatetimeIndex,
        universe: UniverseProvider,
        initial_capital: float,
        effective_timing: str,
        progress_callback: Callable[[float, str], None] | None = None,
        audit_warnings: list[str] | None = None,
    ) -> tuple[pd.Series, pd.Series, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame]:
        """Run day-by-day share-drifting portfolio simulation with realistic turnover and costs."""
        columns = prices.columns
        n_assets = len(columns)
        n_days = len(eval_dates)
        min_history = self.strategy.min_history_days
        price_index = prices.index

        col_to_idx = {col: idx for idx, col in enumerate(columns)}

        def _signal_date_for(dt: pd.Timestamp) -> tuple[pd.Timestamp | None, int]:
            p_loc = int(price_index.get_loc(dt))
            if effective_timing == "next_open":
                if p_loc <= 0:
                    return None, -1
                return price_index[p_loc - 1], p_loc - 1
            return dt, p_loc

        has_any_valid_signal_date = any(
            _signal_date_for(dt)[1] >= min_history for dt in eval_dates
        )

        if not has_any_valid_signal_date:
            msg = (
                f"Insufficient price history for strategy min_history_days={min_history}; "
                "falling back to equal-weight allocation."
            )
            logger.warning(msg)
            if audit_warnings is not None:
                audit_warnings.append(msg)
        else:
            leading_cash_days = 0
            for dt in eval_dates:
                s_dt, s_loc = _signal_date_for(dt)
                if s_dt is not None and s_loc >= min_history:
                    break
                leading_cash_days += 1
            if leading_cash_days > 0:
                msg = (
                    f"Portfolio held 100% cash for {leading_cash_days} leading evaluation day(s) "
                    f"while waiting for strategy warmup (min_history_days={min_history})."
                )
                logger.warning(msg)
                if audit_warnings is not None:
                    audit_warnings.append(msg)

        estimated_rebalances = max(1, (n_days + self.rebalance_every - 1) // self.rebalance_every)
        rebalances_done = 0

        equity_vals = np.empty(n_days, dtype=float)
        net_ret_vals = np.empty(n_days, dtype=float)
        gross_ret_vals = np.empty(n_days, dtype=float)
        turnover_vals = np.zeros(n_days, dtype=float)
        weights_mat = np.zeros((n_days, n_assets), dtype=float)
        signal_panel_rows: dict[pd.Timestamp, dict[str, float]] = {}

        equity = float(initial_capital)
        current_weights = np.zeros(n_assets, dtype=float)
        last_scheduled_idx: int | None = None
        daily_cash_ret = (
            self.cash_return_rate / float(self.annualization_factor)
            if self.cash_return_rate > 0.0
            else 0.0
        )

        for i, dt in enumerate(eval_dates):
            sig_dt, sig_loc = _signal_date_for(dt)

            scheduled_rebalance = False
            reconstitution_exit = False

            if has_any_valid_signal_date:
                if sig_dt is not None and sig_loc >= min_history:
                    if last_scheduled_idx is None:
                        scheduled_rebalance = True
                    elif (i - last_scheduled_idx) >= self.rebalance_every:
                        scheduled_rebalance = True
            else:
                if i == 0:
                    scheduled_rebalance = True

            if (
                not scheduled_rebalance
                and self.rebalance_on_reconstitution
                and universe.is_dynamic
                and sig_dt is not None
                and np.any(current_weights > 1e-12)
            ):
                active_set = set(universe.get_constituents(dt))
                for col, idx in col_to_idx.items():
                    if current_weights[idx] > 1e-12 and col not in active_set:
                        reconstitution_exit = True
                        break

            raw_ret = daily_returns.loc[dt].reindex(columns).to_numpy(dtype=float)
            delisted_held_mask = (current_weights > 1e-12) & (~np.isfinite(raw_ret))
            force_rebalance = bool(np.any(delisted_held_mask))
            clean_ret = np.where(np.isfinite(raw_ret), raw_ret, 0.0)

            def _resolve_target(
                pre_trade_weights: np.ndarray,
                force_rebalance: bool = False,
            ) -> np.ndarray | None:
                nonlocal last_scheduled_idx, rebalances_done
                if not (scheduled_rebalance or reconstitution_exit or force_rebalance):
                    return None

                computed: np.ndarray | None = None
                if has_any_valid_signal_date and sig_dt is not None and sig_loc >= min_history:
                    computed, scores = self._compute_target_for_date(
                        prices=prices,
                        daily_returns=daily_returns,
                        universe=universe,
                        sig_dt=sig_dt,
                        columns=columns,
                        prev_weights=pre_trade_weights,
                        membership_dt=dt,
                    )
                    if scheduled_rebalance:
                        last_scheduled_idx = i
                        if scores:
                            signal_panel_rows[sig_dt] = {
                                k: float(v) for k, v in scores.items() if np.isfinite(v)
                            }
                elif not has_any_valid_signal_date:
                    ref_dt = sig_dt if sig_dt is not None else dt
                    active_syms = [
                        s for s in universe.get_constituents(dt)
                        if s in prices.columns and pd.notna(prices.loc[ref_dt, s])
                    ]
                    computed = np.zeros(n_assets, dtype=float)
                    if active_syms:
                        eq_w = 1.0 / len(active_syms)
                        for sym in active_syms:
                            computed[col_to_idx[sym]] = eq_w
                    if scheduled_rebalance:
                        last_scheduled_idx = i

                if computed is not None and progress_callback:
                    rebalances_done += 1
                    pct = 0.45 + 0.35 * min(rebalances_done / max(estimated_rebalances, rebalances_done), 1.0)
                    date_str = dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt)
                    progress_callback(pct, f"Rebalancing strategy ({rebalances_done}) - {date_str}")
                return computed

            if effective_timing == "next_open":
                p_loc = int(price_index.get_loc(dt))
                prev_dt = price_index[p_loc - 1] if p_loc > 0 else None

                if prev_dt is not None and dt in adj_opens.index:
                    prev_close = prices.loc[prev_dt].reindex(columns).to_numpy(dtype=float)
                    today_open = adj_opens.loc[dt].reindex(columns).to_numpy(dtype=float)
                    today_close = prices.loc[dt].reindex(columns).to_numpy(dtype=float)

                    valid_open = (
                        np.isfinite(prev_close) & (prev_close > 0.0)
                        & np.isfinite(today_open) & (today_open > 0.0)
                        & np.isfinite(today_close) & (today_close > 0.0)
                    )
                    r_overnight = np.where(valid_open, (today_open / prev_close) - 1.0, 0.0)
                    r_intraday = np.where(valid_open, (today_close / today_open) - 1.0, clean_ret)
                else:
                    r_overnight = np.zeros(n_assets, dtype=float)
                    r_intraday = clean_ret

                # 1. Overnight return on prior weights (close[t-1] -> open[t])
                ov_ret = float(np.dot(current_weights, r_overnight))
                open_equity = equity * (1.0 + ov_ret)
                if (1.0 + ov_ret) > 0.0:
                    open_weights = current_weights * (1.0 + r_overnight) / (1.0 + ov_ret)
                else:
                    open_weights = np.zeros(n_assets, dtype=float)

                # 2. Resolve target weights using actual open-drifted weights
                target_w = _resolve_target(open_weights, force_rebalance=force_rebalance)
                if target_w is None and force_rebalance:
                    target_w = open_weights.copy()
                    target_w[delisted_held_mask] = 0.0

                if target_w is not None:
                    day_turnover = float(np.abs(target_w - open_weights).sum())
                    cost_amt = (
                        float(self.execution_model.apply_costs(notional=open_equity, turnover=day_turnover))
                        if open_equity > 0.0
                        else 0.0
                    )
                    cost_amt = min(max(cost_amt, 0.0), max(open_equity, 0.0))
                    post_trade_equity = open_equity - cost_amt
                    active_weights = target_w.copy()
                else:
                    day_turnover = 0.0
                    post_trade_equity = open_equity
                    active_weights = open_weights

                # 3. Intraday return on active weights (open[t] -> close[t]) plus daily yield on held cash
                intra_cash_w = max(1.0 - float(active_weights.sum()), 0.0)
                intra_ret = float(np.dot(active_weights, r_intraday)) + intra_cash_w * daily_cash_ret
                day_gross_ret = (1.0 + ov_ret) * (1.0 + intra_ret) - 1.0
                post_equity = post_trade_equity * (1.0 + intra_ret)
                if (1.0 + intra_ret) > 0.0:
                    end_weights = active_weights * (1.0 + r_intraday) / (1.0 + intra_ret)
                else:
                    end_weights = np.zeros(n_assets, dtype=float)
            else:
                # Standard close-of-day execution:
                # 1. Mark-to-market prior weights on day t's return plus yield on uninvested cash
                cash_w = max(1.0 - float(current_weights.sum()), 0.0)
                day_gross_ret = float(np.dot(current_weights, clean_ret)) + cash_w * daily_cash_ret
                pre_equity = equity * (1.0 + day_gross_ret)
                if (1.0 + day_gross_ret) > 0.0:
                    drifted_weights = current_weights * (1.0 + clean_ret) / (1.0 + day_gross_ret)
                else:
                    drifted_weights = np.zeros(n_assets, dtype=float)

                # 2. Resolve target weights using actual close-drifted weights
                target_w = _resolve_target(drifted_weights, force_rebalance=force_rebalance)
                if target_w is None and force_rebalance:
                    target_w = drifted_weights.copy()
                    target_w[delisted_held_mask] = 0.0

                if target_w is not None:
                    day_turnover = float(np.abs(target_w - drifted_weights).sum())
                    cost_amt = (
                        float(self.execution_model.apply_costs(notional=pre_equity, turnover=day_turnover))
                        if pre_equity > 0.0
                        else 0.0
                    )
                    cost_amt = min(max(cost_amt, 0.0), max(pre_equity, 0.0))
                    post_equity = pre_equity - cost_amt
                    end_weights = target_w.copy()
                else:
                    day_turnover = 0.0
                    post_equity = pre_equity
                    end_weights = drifted_weights

            net_ret = (post_equity / equity) - 1.0 if equity > 0.0 else 0.0
            equity = post_equity
            current_weights = end_weights

            equity_vals[i] = equity
            net_ret_vals[i] = net_ret
            gross_ret_vals[i] = day_gross_ret
            turnover_vals[i] = day_turnover
            weights_mat[i, :] = current_weights

        equity_curve = pd.Series(equity_vals, index=eval_dates, dtype=float)
        net_returns = pd.Series(net_ret_vals, index=eval_dates, dtype=float)
        gross_returns = pd.Series(gross_ret_vals, index=eval_dates, dtype=float)
        turnover_series = pd.Series(turnover_vals, index=eval_dates, dtype=float)
        weights_df = pd.DataFrame(weights_mat, index=eval_dates, columns=columns)
        signal_panel = (
            pd.DataFrame.from_dict(signal_panel_rows, orient="index")
            .sort_index()
            .reindex(columns=columns)
            if signal_panel_rows
            else pd.DataFrame(columns=columns)
        )

        return equity_curve, net_returns, gross_returns, weights_df, turnover_series, signal_panel

    def _align_market_data(
        self,
        price_data: dict[str, pd.DataFrame],
        include_opens: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str], int]:
        """Align adjusted close and optional adjusted open prices without post-delisting ffill."""
        adj_close_series: list[pd.Series] = []
        adj_open_series: list[pd.Series] = []
        dropped_symbols: list[str] = []

        for symbol, df in price_data.items():
            if df.empty or "adj_close" not in df.columns:
                dropped_symbols.append(symbol)
                continue

            clean = df if df.index.is_monotonic_increasing else df.sort_index()
            if not clean.index.is_unique:
                clean = clean[~clean.index.duplicated(keep="last")]
            raw_adj = clean["adj_close"]
            if not pd.api.types.is_numeric_dtype(raw_adj):
                raw_adj = pd.to_numeric(raw_adj, errors="coerce")
            adj_close = raw_adj.where(raw_adj > 0.0)
            if not adj_close.notna().any():
                dropped_symbols.append(symbol)
                continue

            adj_close_series.append(adj_close.rename(symbol))

            if include_opens and "open" in clean.columns and "close" in clean.columns:
                raw_open = clean["open"]
                if not pd.api.types.is_numeric_dtype(raw_open):
                    raw_open = pd.to_numeric(raw_open, errors="coerce")
                raw_open = raw_open.where(raw_open > 0.0)
                raw_close = clean["close"]
                if not pd.api.types.is_numeric_dtype(raw_close):
                    raw_close = pd.to_numeric(raw_close, errors="coerce")
                raw_close = raw_close.where(raw_close > 0.0)
                adj_factor = adj_close / raw_close
                adj_open = raw_open * adj_factor
                adj_open = adj_open.where(adj_open > 0.0)
                if adj_open.notna().any():
                    adj_open_series.append(adj_open.rename(symbol))

        if not adj_close_series:
            return pd.DataFrame(), pd.DataFrame(), sorted(dropped_symbols), 0

        prices = pd.concat(adj_close_series, axis=1)
        if not prices.index.is_monotonic_increasing:
            prices = prices.sort_index()
        prices = prices.dropna(axis=1, how="all").dropna(how="all")

        # Forward-fill ONLY short interior gaps between each symbol's first and last real bar.
        # Never forward-fill past a symbol's last valid trading date (prevents ghost delistings).
        stale_fills = 0
        if self.max_ffill_days > 0:
            for col in prices.columns:
                s = prices[col]
                first_valid = s.first_valid_index()
                last_valid = s.last_valid_index()
                if first_valid is None or last_valid is None:
                    continue
                interior = s.loc[first_valid:last_valid]
                missing_before = int(interior.isna().sum())
                if missing_before > 0:
                    filled = interior.ffill(limit=self.max_ffill_days)
                    missing_after = int(filled.isna().sum())
                    stale_fills += missing_before - missing_after
                    prices.loc[first_valid:last_valid, col] = filled

        if include_opens and adj_open_series:
            adj_opens = pd.concat(adj_open_series, axis=1)
            if not adj_opens.index.is_monotonic_increasing:
                adj_opens = adj_opens.sort_index()
            adj_opens = adj_opens.reindex(index=prices.index, columns=prices.columns)
        else:
            adj_opens = pd.DataFrame()

        return prices, adj_opens, sorted(dropped_symbols), stale_fills

    def _align_prices(
        self,
        price_data: dict[str, pd.DataFrame],
        is_dynamic: bool = False,
    ) -> pd.DataFrame:
        """Backward-compatible wrapper returning aligned adjusted-close prices."""
        del is_dynamic
        prices, _, _, _ = self._align_market_data(price_data, include_opens=False)
        return prices
