"""Pre-backtest and embedded cross-sectional alpha signal analyzer (IC, decay, quintiles, correlation)."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from nifty_quant.domain.signals.models import (
    HorizonICStats,
    QuintileBucket,
    SignalComparisonResult,
    SignalDiagnostics,
)
from nifty_quant.domain.strategies.alpha import AlphaModel
from nifty_quant.interfaces.universe_provider import UniverseProvider

DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 10, 21, 63)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute Pearson correlation safely, returning None for degenerate/constant inputs."""
    if len(x) < 3:
        return None
    x_c = x - float(np.mean(x))
    y_c = y - float(np.mean(y))
    denom = float(np.sqrt(np.dot(x_c, x_c) * np.dot(y_c, y_c)))
    if not np.isfinite(denom) or denom <= 1e-15:
        return None
    corr = float(np.dot(x_c, y_c) / denom)
    return corr if np.isfinite(corr) else None


def _safe_spearman(s1: pd.Series, s2: pd.Series, min_pairs: int = 5) -> float | None:
    """Compute cross-sectional Spearman rank correlation on overlapping finite entries."""
    common = pd.concat([s1, s2], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(common) < min_pairs:
        return None
    r1 = common.iloc[:, 0].rank(method="average").to_numpy(dtype=float)
    r2 = common.iloc[:, 1].rank(method="average").to_numpy(dtype=float)
    return _safe_pearson(r1, r2)


def _quantile_label(q: int, n_quantiles: int) -> str:
    if q == 1:
        return f"Q1 (Low)"
    if q == n_quantiles:
        return f"Q{q} (High)"
    return f"Q{q}"


class SignalAnalyzer:
    """Evaluates raw cross-sectional alpha signals independently of portfolio construction."""

    def __init__(
        self,
        min_cross_section: int = 5,
        annualization_factor: int = 252,
    ) -> None:
        self.min_cross_section = max(3, int(min_cross_section))
        self.annualization_factor = int(annualization_factor)

    def build_signal_panel(
        self,
        alpha: AlphaModel,
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        universe: UniverseProvider,
        eval_dates: pd.DatetimeIndex,
        sample_every: int = 21,
        min_history_override: int | None = None,
    ) -> pd.DataFrame:
        """Sample point-in-time cross-sectional alpha scores strictly on active constituents."""
        if prices.empty or len(eval_dates) == 0:
            return pd.DataFrame()

        min_history = max(
            alpha.min_history_days,
            int(min_history_override) if min_history_override is not None else 0,
        )
        price_index = prices.index
        rows: dict[pd.Timestamp, dict[str, float]] = {}
        last_sample_idx: int | None = None

        for i, dt in enumerate(eval_dates):
            if dt not in price_index:
                continue
            p_loc = int(price_index.get_loc(dt))
            if p_loc < min_history:
                continue
            if last_sample_idx is not None and (i - last_sample_idx) < sample_every:
                continue

            active = universe.get_constituents(dt)
            eligible = [s for s in active if s in prices.columns and pd.notna(prices.loc[dt, s])]
            if not eligible:
                continue

            scores = alpha.compute_signals(
                prices=prices.loc[:dt, eligible],
                daily_returns=daily_returns.loc[:dt, eligible],
                as_of=dt,
            )
            if scores:
                rows[dt] = {k: float(v) for k, v in scores.items() if np.isfinite(v)}
                last_sample_idx = i

        if not rows:
            return pd.DataFrame(columns=prices.columns)
        panel = pd.DataFrame.from_dict(rows, orient="index").sort_index()
        return panel.reindex(columns=prices.columns)

    def analyze_panel(
        self,
        signal_panel: pd.DataFrame,
        prices: pd.DataFrame,
        signal_name: str = "signal",
        primary_horizon: int = 21,
        horizons: Sequence[int] = DEFAULT_HORIZONS,
        n_quantiles: int = 5,
    ) -> SignalDiagnostics:
        """Compute IC decay, quantile spreads, monotonicity, and rank autocorrelation."""
        clean_horizons = tuple(sorted({int(h) for h in horizons if int(h) >= 1} | {int(primary_horizon)}))
        if signal_panel.empty or prices.empty:
            empty_ic = tuple(
                HorizonICStats(h, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
                for h in clean_horizons
            )
            return SignalDiagnostics(
                signal_name=signal_name,
                primary_horizon=int(primary_horizon),
                horizons=clean_horizons,
                ic_by_horizon=empty_ic,
                ic_series=pd.Series(dtype=float),
                quintiles=(),
                long_short_spread_period=0.0,
                long_short_spread_annual=0.0,
                quintile_monotonicity=0.0,
                mean_rank_autocorrelation=0.0,
                n_rebalances=0,
            )

        panel = signal_panel.sort_index()
        sorted_prices = prices.sort_index()

        # 1. Cross-sectional IC & IC Decay across all horizons
        ic_stats_list: list[HorizonICStats] = []
        primary_ic_series = pd.Series(dtype=float)

        for h in clean_horizons:
            # Strictly forward return from t -> t+h (no lookahead; tail h bars are NaN)
            fwd_returns = sorted_prices.shift(-h) / sorted_prices - 1.0
            rank_ics: dict[pd.Timestamp, float] = {}
            pearson_ics: list[float] = []

            for dt in panel.index:
                if dt not in fwd_returns.index:
                    continue
                sig_row = panel.loc[dt]
                ret_row = fwd_returns.loc[dt]
                common = pd.concat([sig_row, ret_row], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
                if len(common) < self.min_cross_section:
                    continue

                x = common.iloc[:, 0].to_numpy(dtype=float)
                y = common.iloc[:, 1].to_numpy(dtype=float)
                xr = common.iloc[:, 0].rank(method="average").to_numpy(dtype=float)
                yr = common.iloc[:, 1].rank(method="average").to_numpy(dtype=float)

                r_ic = _safe_pearson(xr, yr)
                p_ic = _safe_pearson(x, y)
                if r_ic is not None:
                    rank_ics[dt] = r_ic
                if p_ic is not None:
                    pearson_ics.append(p_ic)

            ic_ser = pd.Series(rank_ics, dtype=float).sort_index()
            if h == primary_horizon:
                primary_ic_series = ic_ser

            n_p = len(ic_ser)
            if n_p > 0:
                mean_r = float(ic_ser.mean())
                std_r = float(ic_ser.std(ddof=1)) if n_p > 1 else 0.0
                if not np.isfinite(std_r):
                    std_r = 0.0
                icir = float(mean_r / std_r) if std_r > 1e-12 else 0.0
                tstat = float(mean_r / (std_r / np.sqrt(n_p))) if (n_p > 1 and std_r > 1e-12) else 0.0
                hit = float((ic_ser > 0.0).mean())
                mean_p = float(np.mean(pearson_ics)) if pearson_ics else 0.0
            else:
                mean_r = std_r = icir = tstat = hit = mean_p = 0.0

            ic_stats_list.append(
                HorizonICStats(
                    horizon_days=h,
                    mean_rank_ic=mean_r,
                    std_rank_ic=std_r,
                    rank_icir=icir,
                    rank_ic_tstat=tstat,
                    hit_rate=hit,
                    mean_pearson_ic=mean_p,
                    n_periods=n_p,
                )
            )

        # 2. Quantile (quintile) portfolio return buckets at primary_horizon
        fwd_primary = sorted_prices.shift(-primary_horizon) / sorted_prices - 1.0
        bucket_returns: dict[int, list[float]] = {q: [] for q in range(1, n_quantiles + 1)}
        bucket_counts: dict[int, list[int]] = {q: [] for q in range(1, n_quantiles + 1)}

        for dt in panel.index:
            if dt not in fwd_primary.index:
                continue
            common = pd.concat([panel.loc[dt], fwd_primary.loc[dt]], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
            if len(common) < max(n_quantiles, self.min_cross_section):
                continue

            # Rank-percentile bucketing handles tied signal values without dropping bins
            ranks = common.iloc[:, 0].rank(method="first").to_numpy(dtype=float)
            buckets = np.floor(((ranks - 1.0) / float(len(ranks))) * float(n_quantiles)).astype(int) + 1
            buckets = np.clip(buckets, 1, n_quantiles)
            rets = common.iloc[:, 1].to_numpy(dtype=float)

            for q in range(1, n_quantiles + 1):
                mask = buckets == q
                if np.any(mask):
                    bucket_returns[q].append(float(np.mean(rets[mask])))
                    bucket_counts[q].append(int(np.sum(mask)))

        periods_per_year = float(self.annualization_factor) / float(max(primary_horizon, 1))
        quintile_list: list[QuintileBucket] = []
        for q in range(1, n_quantiles + 1):
            vals = bucket_returns[q]
            mean_per = float(np.mean(vals)) if vals else 0.0
            if vals and (1.0 + mean_per) > 0.0:
                ann_ret = float((1.0 + mean_per) ** periods_per_year - 1.0)
            elif vals:
                ann_ret = -1.0
            else:
                ann_ret = 0.0
            avg_cnt = float(np.mean(bucket_counts[q])) if bucket_counts[q] else 0.0
            quintile_list.append(
                QuintileBucket(
                    quantile=q,
                    label=_quantile_label(q, n_quantiles),
                    mean_period_return=mean_per,
                    annualized_return=ann_ret,
                    avg_count=avg_cnt,
                )
            )

        if len(quintile_list) >= 2 and any(b.avg_count > 0 for b in quintile_list):
            ls_period = quintile_list[-1].mean_period_return - quintile_list[0].mean_period_return
            ls_annual = quintile_list[-1].annualized_return - quintile_list[0].annualized_return
            q_indices = np.arange(1, len(quintile_list) + 1, dtype=float)
            q_means = np.array([b.mean_period_return for b in quintile_list], dtype=float)
            mono = _safe_pearson(
                pd.Series(q_indices).rank(method="average").to_numpy(dtype=float),
                pd.Series(q_means).rank(method="average").to_numpy(dtype=float),
            )
            monotonicity = mono if mono is not None else 0.0
        else:
            ls_period = 0.0
            ls_annual = 0.0
            monotonicity = 0.0

        # 3. Lag-1 cross-sectional rank autocorrelation between consecutive rebalances
        autocorrs: list[float] = []
        panel_dates = list(panel.index)
        for idx in range(1, len(panel_dates)):
            ac = _safe_spearman(
                panel.loc[panel_dates[idx - 1]],
                panel.loc[panel_dates[idx]],
                min_pairs=self.min_cross_section,
            )
            if ac is not None:
                autocorrs.append(ac)
        mean_autocorr = float(np.mean(autocorrs)) if autocorrs else 0.0

        return SignalDiagnostics(
            signal_name=signal_name,
            primary_horizon=int(primary_horizon),
            horizons=clean_horizons,
            ic_by_horizon=tuple(ic_stats_list),
            ic_series=primary_ic_series,
            quintiles=tuple(quintile_list),
            long_short_spread_period=float(ls_period),
            long_short_spread_annual=float(ls_annual),
            quintile_monotonicity=float(monotonicity),
            mean_rank_autocorrelation=mean_autocorr,
            n_rebalances=len(panel),
        )

    def compare_alphas(
        self,
        alphas: Mapping[str, AlphaModel],
        prices: pd.DataFrame,
        daily_returns: pd.DataFrame,
        universe: UniverseProvider,
        eval_dates: pd.DatetimeIndex,
        sample_every: int = 21,
        primary_horizon: int = 21,
        horizons: Sequence[int] = DEFAULT_HORIZONS,
        n_quantiles: int = 5,
    ) -> SignalComparisonResult:
        """Evaluate multiple alpha models over identical dates and compute cross-signal correlation."""
        panels: dict[str, pd.DataFrame] = {}
        diagnostics: dict[str, SignalDiagnostics] = {}

        # Align rebalance sampling grid across alphas when possible so pairwise
        # cross-sectional rank correlations evaluate on identical dates.
        common_min_history: int | None = None
        if alphas and not prices.empty and len(eval_dates) > 0:
            max_req = max(a.min_history_days for a in alphas.values())
            price_index = prices.index
            has_common = any(
                dt in price_index and int(price_index.get_loc(dt)) >= max_req
                for dt in eval_dates
            )
            if has_common:
                common_min_history = max_req

        for name, alpha in alphas.items():
            panel = self.build_signal_panel(
                alpha=alpha,
                prices=prices,
                daily_returns=daily_returns,
                universe=universe,
                eval_dates=eval_dates,
                sample_every=sample_every,
                min_history_override=common_min_history,
            )
            panels[name] = panel
            diagnostics[name] = self.analyze_panel(
                signal_panel=panel,
                prices=prices,
                signal_name=name,
                primary_horizon=primary_horizon,
                horizons=horizons,
                n_quantiles=n_quantiles,
            )

        names = list(alphas.keys())
        corr_mat = pd.DataFrame(np.eye(len(names), dtype=float), index=names, columns=names)

        for i, name_a in enumerate(names):
            for j in range(i + 1, len(names)):
                name_b = names[j]
                pa, pb = panels[name_a], panels[name_b]
                common_dates = pa.index.intersection(pb.index)
                corrs: list[float] = []
                for dt in common_dates:
                    c = _safe_spearman(pa.loc[dt], pb.loc[dt], min_pairs=self.min_cross_section)
                    if c is not None:
                        corrs.append(c)
                val = float(np.mean(corrs)) if corrs else 0.0
                corr_mat.loc[name_a, name_b] = val
                corr_mat.loc[name_b, name_a] = val

        return SignalComparisonResult(
            diagnostics_by_signal=diagnostics,
            correlation_matrix=corr_mat,
        )
