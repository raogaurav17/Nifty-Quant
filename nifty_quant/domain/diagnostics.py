"""Deep backtest diagnostics: active metrics, tail risk, drawdown episodes, rolling stability, heatmap, attribution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from nifty_quant.domain.benchmarks import BenchmarkSeries

_MONTH_NAMES = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


@dataclass(frozen=True)
class ActiveMetrics:
    """Benchmark-relative performance and risk metrics."""

    benchmark_name: str
    benchmark_label: str
    alpha_annual: float
    beta: float
    tracking_error_annual: float
    information_ratio: float
    up_capture: float
    down_capture: float
    active_share: float | None
    excess_total_return: float
    excess_annual_return: float


@dataclass(frozen=True)
class TailMetrics:
    """Higher-moment and downside tail risk statistics."""

    skewness: float
    excess_kurtosis: float
    cvar_95: float
    cvar_99: float
    ulcer_index: float
    positive_days_pct: float


@dataclass(frozen=True)
class DrawdownEpisode:
    """Summary of a single peak-to-trough-to-recovery drawdown episode."""

    peak_date: date
    trough_date: date
    recovery_date: date | None
    depth: float
    duration_days: int
    recovery_days: int | None


@dataclass(frozen=True)
class AttributionSummary:
    """Gross-to-net return attribution and capital deployment exposure stats."""

    gross_total_return: float
    net_total_return: float
    gross_annual_return: float
    net_annual_return: float
    cost_drag_total: float
    cost_drag_annual_bps: float
    avg_invested_weight: float
    avg_cash_weight: float
    min_invested_weight: float
    max_invested_weight: float


@dataclass(frozen=True)
class BacktestDiagnostics:
    """Complete benchmark-relative and time-series diagnostics bundle for a backtest run."""

    primary_benchmark: BenchmarkSeries
    equal_weight_benchmark: BenchmarkSeries
    active_vs_primary: ActiveMetrics
    active_vs_equal_weight: ActiveMetrics
    tail: TailMetrics
    attribution: AttributionSummary
    drawdown_series: pd.Series
    top_drawdowns: tuple[DrawdownEpisode, ...]
    rolling_window: int
    rolling_sharpe: pd.Series
    rolling_vol: pd.Series
    rolling_beta: pd.Series
    monthly_returns: dict[int, dict[str, float]]


def compute_active_metrics(
    strategy_returns: pd.Series,
    strategy_total_return: float,
    strategy_annual_return: float,
    benchmark: BenchmarkSeries,
    risk_free_rate: float = 0.065,
    annualization_factor: int = 252,
    strategy_weights: pd.DataFrame | None = None,
) -> ActiveMetrics:
    """Compute Alpha, Beta, Tracking Error, IR, Up/Down Capture, and optional Active Share."""
    aligned = pd.concat(
        [strategy_returns.rename("strat"), benchmark.returns.rename("bench")],
        axis=1,
    ).dropna()

    if len(aligned) < 2:
        return ActiveMetrics(
            benchmark_name=benchmark.name,
            benchmark_label=benchmark.label,
            alpha_annual=0.0,
            beta=0.0,
            tracking_error_annual=0.0,
            information_ratio=0.0,
            up_capture=0.0,
            down_capture=0.0,
            active_share=None,
            excess_total_return=strategy_total_return - benchmark.metrics.total_return,
            excess_annual_return=strategy_annual_return - benchmark.metrics.annual_return,
        )

    rp = aligned["strat"].to_numpy(dtype=float)
    rb = aligned["bench"].to_numpy(dtype=float)
    daily_rf = risk_free_rate / float(annualization_factor)

    var_b = float(np.var(rb, ddof=1))
    if np.isfinite(var_b) and var_b > 1e-16:
        cov_pb = float(np.cov(rp, rb, ddof=1)[0, 1])
        beta = cov_pb / var_b
        alpha_daily = float(np.mean(rp - daily_rf) - beta * np.mean(rb - daily_rf))
        alpha_annual = alpha_daily * float(annualization_factor)
    else:
        beta = 0.0
        alpha_annual = 0.0

    active_ret = rp - rb
    active_std = float(np.std(active_ret, ddof=1))
    if np.isfinite(active_std) and active_std > 1e-15:
        te_annual = active_std * float(np.sqrt(annualization_factor))
        ir = float(np.mean(active_ret) / active_std * np.sqrt(annualization_factor))
    else:
        te_annual = 0.0
        ir = 0.0

    up_mask = rb > 0.0
    down_mask = rb < 0.0
    up_bench_sum = float(np.sum(rb[up_mask])) if np.any(up_mask) else 0.0
    down_bench_sum = float(np.sum(rb[down_mask])) if np.any(down_mask) else 0.0
    up_capture = float(np.sum(rp[up_mask]) / up_bench_sum) if abs(up_bench_sum) > 1e-15 else 0.0
    down_capture = float(np.sum(rp[down_mask]) / down_bench_sum) if abs(down_bench_sum) > 1e-15 else 0.0

    # Exact Active Share = mean_t 0.5 * (|c_p - c_b| + sum_i |w_p,i - w_b,i|) in [0, 1]
    active_share: float | None = None
    if strategy_weights is not None and benchmark.weights is not None:
        common_dates = strategy_weights.index.intersection(benchmark.weights.index)
        if len(common_dates) > 0:
            all_cols = strategy_weights.columns.union(benchmark.weights.columns)
            wp = strategy_weights.reindex(index=common_dates, columns=all_cols, fill_value=0.0).fillna(0.0)
            wb = benchmark.weights.reindex(index=common_dates, columns=all_cols, fill_value=0.0).fillna(0.0)
            cp = (1.0 - wp.sum(axis=1)).clip(lower=0.0)
            cb = (1.0 - wb.sum(axis=1)).clip(lower=0.0)
            daily_as = 0.5 * ((wp - wb).abs().sum(axis=1) + (cp - cb).abs())
            active_share = float(daily_as.mean())

    return ActiveMetrics(
        benchmark_name=benchmark.name,
        benchmark_label=benchmark.label,
        alpha_annual=float(alpha_annual),
        beta=float(beta),
        tracking_error_annual=float(te_annual),
        information_ratio=float(ir),
        up_capture=float(up_capture),
        down_capture=float(down_capture),
        active_share=active_share,
        excess_total_return=float(strategy_total_return - benchmark.metrics.total_return),
        excess_annual_return=float(strategy_annual_return - benchmark.metrics.annual_return),
    )


def compute_drawdown_series(
    equity_curve: pd.Series,
    initial_capital: float | None = None,
) -> pd.Series:
    """Return daily underwater fractional drawdown series (<= 0.0)."""
    if equity_curve.empty:
        return pd.Series(dtype=float)

    start_peak = float(initial_capital) if initial_capital is not None else float(equity_curve.iloc[0])
    running_max = equity_curve.cummax().clip(lower=start_peak)
    return ((equity_curve - running_max) / running_max.replace(0.0, np.nan)).fillna(0.0)


def extract_top_drawdowns(
    drawdown_series: pd.Series,
    top_n: int = 5,
) -> tuple[DrawdownEpisode, ...]:
    """Identify the top-N deepest peak-to-trough-to-recovery drawdown episodes."""
    if drawdown_series.empty:
        return ()

    dates = list(drawdown_series.index)
    vals = drawdown_series.to_numpy(dtype=float)
    episodes: list[DrawdownEpisode] = []

    in_dd = False
    peak_idx = 0
    trough_idx = 0
    min_dd = 0.0

    for i, dd in enumerate(vals):
        if dd < -1e-9:
            if not in_dd:
                in_dd = True
                peak_idx = max(i - 1, 0)
                trough_idx = i
                min_dd = dd
            elif dd < min_dd:
                min_dd = dd
                trough_idx = i
        else:
            if in_dd:
                episodes.append(
                    DrawdownEpisode(
                        peak_date=dates[peak_idx].date(),
                        trough_date=dates[trough_idx].date(),
                        recovery_date=dates[i].date(),
                        depth=float(min_dd),
                        duration_days=int(i - peak_idx),
                        recovery_days=int(i - trough_idx),
                    )
                )
                in_dd = False

    if in_dd:
        last_idx = len(dates) - 1
        episodes.append(
            DrawdownEpisode(
                peak_date=dates[peak_idx].date(),
                trough_date=dates[trough_idx].date(),
                recovery_date=None,
                depth=float(min_dd),
                duration_days=int(last_idx - peak_idx),
                recovery_days=None,
            )
        )

    episodes.sort(key=lambda ep: ep.depth)
    return tuple(episodes[:top_n])


def compute_tail_metrics(
    returns: pd.Series,
    drawdown_series: pd.Series,
) -> TailMetrics:
    """Compute skewness, excess kurtosis, 95%/99% daily CVaR, Ulcer Index, and win-day rate."""
    if returns.empty:
        return TailMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    clean = returns.dropna()
    vals = clean.to_numpy(dtype=float)
    skew = float(clean.skew()) if len(clean) >= 3 else 0.0
    kurt = float(clean.kurt()) if len(clean) >= 4 else 0.0
    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurt):
        kurt = 0.0

    q05 = float(np.quantile(vals, 0.05))
    q01 = float(np.quantile(vals, 0.01))
    tail_95 = vals[vals <= q05]
    tail_99 = vals[vals <= q01]
    cvar_95 = float(np.mean(tail_95)) if len(tail_95) > 0 else q05
    cvar_99 = float(np.mean(tail_99)) if len(tail_99) > 0 else q01

    dd_vals = drawdown_series.to_numpy(dtype=float) if not drawdown_series.empty else np.zeros(1)
    ulcer = float(np.sqrt(np.mean(np.square(dd_vals))))
    pos_pct = float(np.mean(vals > 0.0))

    return TailMetrics(
        skewness=skew,
        excess_kurtosis=kurt,
        cvar_95=cvar_95,
        cvar_99=cvar_99,
        ulcer_index=ulcer,
        positive_days_pct=pos_pct,
    )


def compute_monthly_returns(returns: pd.Series) -> dict[int, dict[str, float]]:
    """Build a calendar heatmap dictionary ``{year: {'Jan': r, ..., 'YTD': r}}``."""
    if returns.empty:
        return {}

    heatmap: dict[int, dict[str, float]] = {}
    grouped = returns.groupby([returns.index.year, returns.index.month])
    for (yr, mo), grp in grouped:
        year_int = int(yr)
        month_name = _MONTH_NAMES[int(mo) - 1]
        heatmap.setdefault(year_int, {})[month_name] = float((1.0 + grp).prod() - 1.0)

    for yr, grp in returns.groupby(returns.index.year):
        heatmap.setdefault(int(yr), {})["YTD"] = float((1.0 + grp).prod() - 1.0)

    return dict(sorted(heatmap.items()))


def compute_rolling_metrics(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    window: int = 126,
    risk_free_rate: float = 0.065,
    annualization_factor: int = 252,
) -> tuple[int, pd.Series, pd.Series, pd.Series]:
    """Compute rolling annualized Sharpe, Volatility, and Beta over ``window`` trading days."""
    n = len(strategy_returns)
    if n < 20:
        empty = pd.Series(dtype=float)
        return 0, empty, empty, empty

    eff_window = window if n >= window else max(20, n // 3)
    daily_rf = risk_free_rate / float(annualization_factor)
    excess = strategy_returns - daily_rf

    roll_mean = excess.rolling(eff_window).mean()
    roll_std = strategy_returns.rolling(eff_window).std(ddof=1)
    roll_vol = roll_std * float(np.sqrt(annualization_factor))
    roll_sharpe = (roll_mean / roll_std.replace(0.0, np.nan)) * float(np.sqrt(annualization_factor))

    aligned_bench = benchmark_returns.reindex(strategy_returns.index)
    roll_cov = strategy_returns.rolling(eff_window).cov(aligned_bench)
    roll_var = aligned_bench.rolling(eff_window).var(ddof=1)
    roll_beta = roll_cov / roll_var.replace(0.0, np.nan)

    return (
        eff_window,
        roll_sharpe.dropna(),
        roll_vol.dropna(),
        roll_beta.dropna(),
    )


def compute_attribution_summary(
    gross_returns: pd.Series,
    net_returns: pd.Series,
    weights_df: pd.DataFrame,
    annualization_factor: int = 252,
) -> AttributionSummary:
    """Compute gross-to-net transaction cost drag and invested vs. cash exposure statistics."""
    gross_src = gross_returns if not gross_returns.empty else net_returns
    n_days = len(net_returns)
    n_years = n_days / float(annualization_factor) if n_days > 0 else 0.0

    gross_total = float((1.0 + gross_src).prod() - 1.0) if not gross_src.empty else 0.0
    net_total = float((1.0 + net_returns).prod() - 1.0) if not net_returns.empty else 0.0

    gross_ann = (
        float((1.0 + gross_total) ** (1.0 / n_years) - 1.0)
        if n_years > 0 and (1.0 + gross_total) > 0.0
        else (-1.0 if n_years > 0 else 0.0)
    )
    net_ann = (
        float((1.0 + net_total) ** (1.0 / n_years) - 1.0)
        if n_years > 0 and (1.0 + net_total) > 0.0
        else (-1.0 if n_years > 0 else 0.0)
    )

    cost_drag_total = gross_total - net_total
    cost_drag_annual_bps = (gross_ann - net_ann) * 10_000.0

    if not weights_df.empty:
        invested = weights_df.sum(axis=1).clip(lower=0.0, upper=1.0)
        avg_inv = float(invested.mean())
        min_inv = float(invested.min())
        max_inv = float(invested.max())
    else:
        avg_inv = min_inv = max_inv = 0.0

    return AttributionSummary(
        gross_total_return=gross_total,
        net_total_return=net_total,
        gross_annual_return=gross_ann,
        net_annual_return=net_ann,
        cost_drag_total=cost_drag_total,
        cost_drag_annual_bps=cost_drag_annual_bps,
        avg_invested_weight=avg_inv,
        avg_cash_weight=1.0 - avg_inv,
        min_invested_weight=min_inv,
        max_invested_weight=max_inv,
    )


def build_backtest_diagnostics(
    net_returns: pd.Series,
    gross_returns: pd.Series,
    equity_curve: pd.Series,
    weights_df: pd.DataFrame,
    strategy_total_return: float,
    strategy_annual_return: float,
    primary_benchmark: BenchmarkSeries,
    equal_weight_benchmark: BenchmarkSeries,
    initial_capital: float,
    risk_free_rate: float = 0.065,
    annualization_factor: int = 252,
    rolling_window: int = 126,
) -> BacktestDiagnostics:
    """Assemble the complete Phase 2 diagnostics bundle for a backtest run."""
    drawdown_series = compute_drawdown_series(equity_curve, initial_capital=initial_capital)
    top_drawdowns = extract_top_drawdowns(drawdown_series, top_n=5)
    tail = compute_tail_metrics(net_returns, drawdown_series)
    attribution = compute_attribution_summary(
        gross_returns=gross_returns,
        net_returns=net_returns,
        weights_df=weights_df,
        annualization_factor=annualization_factor,
    )
    active_primary = compute_active_metrics(
        strategy_returns=net_returns,
        strategy_total_return=strategy_total_return,
        strategy_annual_return=strategy_annual_return,
        benchmark=primary_benchmark,
        risk_free_rate=risk_free_rate,
        annualization_factor=annualization_factor,
        strategy_weights=weights_df if primary_benchmark.weights is not None else None,
    )
    active_ew = compute_active_metrics(
        strategy_returns=net_returns,
        strategy_total_return=strategy_total_return,
        strategy_annual_return=strategy_annual_return,
        benchmark=equal_weight_benchmark,
        risk_free_rate=risk_free_rate,
        annualization_factor=annualization_factor,
        strategy_weights=weights_df,
    )
    eff_window, roll_sharpe, roll_vol, roll_beta = compute_rolling_metrics(
        strategy_returns=net_returns,
        benchmark_returns=primary_benchmark.returns,
        window=rolling_window,
        risk_free_rate=risk_free_rate,
        annualization_factor=annualization_factor,
    )
    monthly = compute_monthly_returns(net_returns)

    return BacktestDiagnostics(
        primary_benchmark=primary_benchmark,
        equal_weight_benchmark=equal_weight_benchmark,
        active_vs_primary=active_primary,
        active_vs_equal_weight=active_ew,
        tail=tail,
        attribution=attribution,
        drawdown_series=drawdown_series,
        top_drawdowns=top_drawdowns,
        rolling_window=eff_window,
        rolling_sharpe=roll_sharpe,
        rolling_vol=roll_vol,
        rolling_beta=roll_beta,
        monthly_returns=monthly,
    )
