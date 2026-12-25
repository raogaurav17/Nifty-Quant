"""Asynchronous job manager for background backtest and signal comparison execution."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
import logging
import threading
import time
from typing import Any, Callable
import uuid

import pandas as pd

from nifty_quant.application.backtest_runner import BacktestSnapshot, build_backtest_snapshot
from nifty_quant.domain.diagnostics import ActiveMetrics, BacktestDiagnostics
from nifty_quant.domain.signals import SignalComparisonResult, SignalDiagnostics
from nifty_quant.research.api import compare_signals

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    """Execution status for asynchronous background jobs."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class BacktestJob:
    """State and progress container for a single background execution task."""

    job_id: str
    created_at: float
    status: JobStatus
    progress: float
    status_message: str
    overrides: list[str]
    job_type: str = "backtest"
    snapshot: BacktestSnapshot | None = None
    signal_comparison: SignalComparisonResult | None = None
    compare_params: dict[str, Any] | None = None
    error: str | None = None
    listeners: set[Callable[[dict[str, Any]], None]] = field(default_factory=set, repr=False)


def _align_points_to_dates(series: pd.Series, target_dates: list[str]) -> list[dict[str, float | str]]:
    """Sample a date-indexed Series at exact ISO date strings for synchronized chart overlays."""
    if series.empty or not target_dates:
        return []
    by_iso = {str(idx.date()): float(val) for idx, val in series.items()}
    points: list[dict[str, float | str]] = []
    last_val = float(series.iloc[0])
    for iso_d in target_dates:
        val = by_iso.get(iso_d, last_val)
        last_val = val
        points.append({"date": iso_d, "value": val})
    return points


def _serialize_signal_diagnostics(sd: SignalDiagnostics) -> dict[str, Any]:
    return {
        "signal_name": sd.signal_name,
        "primary_horizon": int(sd.primary_horizon),
        "n_rebalances": int(sd.n_rebalances),
        "ic_by_horizon": [
            {
                "horizon_days": int(h.horizon_days),
                "mean_rank_ic": float(h.mean_rank_ic),
                "std_rank_ic": float(h.std_rank_ic),
                "rank_icir": float(h.rank_icir),
                "rank_ic_tstat": float(h.rank_ic_tstat),
                "hit_rate": float(h.hit_rate),
                "mean_pearson_ic": float(h.mean_pearson_ic),
                "n_periods": int(h.n_periods),
            }
            for h in sd.ic_by_horizon
        ],
        "ic_series": [
            {"date": str(idx.date()), "value": float(val)}
            for idx, val in sd.ic_series.items()
        ],
        "quintiles": [
            {
                "quantile": int(q.quantile),
                "label": q.label,
                "mean_period_return": float(q.mean_period_return),
                "annualized_return": float(q.annualized_return),
                "avg_count": float(q.avg_count),
            }
            for q in sd.quintiles
        ],
        "long_short_spread_period": float(sd.long_short_spread_period),
        "long_short_spread_annual": float(sd.long_short_spread_annual),
        "quintile_monotonicity": float(sd.quintile_monotonicity),
        "mean_rank_autocorrelation": float(sd.mean_rank_autocorrelation),
    }


def _serialize_active_metrics(act: ActiveMetrics) -> dict[str, Any]:
    return {
        "benchmark_name": act.benchmark_name,
        "benchmark_label": act.benchmark_label,
        "alpha_annual": float(act.alpha_annual),
        "beta": float(act.beta),
        "tracking_error_annual": float(act.tracking_error_annual),
        "information_ratio": float(act.information_ratio),
        "up_capture": float(act.up_capture),
        "down_capture": float(act.down_capture),
        "active_share": float(act.active_share) if act.active_share is not None else None,
        "excess_total_return": float(act.excess_total_return),
        "excess_annual_return": float(act.excess_annual_return),
    }


def _serialize_diagnostics(
    diag: BacktestDiagnostics,
    chart_dates: list[str],
) -> dict[str, Any]:
    # Downsample rolling series to <= 120 points on their common index
    rolling_idx = diag.rolling_sharpe.index.intersection(diag.rolling_vol.index)
    if len(rolling_idx) > 0:
        step = max(len(rolling_idx) // 120, 1)
        sampled_roll = rolling_idx[::step]
        if sampled_roll[-1] != rolling_idx[-1]:
            sampled_roll = sampled_roll.append(rolling_idx[[-1]])
        roll_dates = [str(dt.date()) for dt in sampled_roll]
        roll_sharpe = [float(diag.rolling_sharpe.loc[dt]) for dt in sampled_roll]
        roll_vol = [float(diag.rolling_vol.loc[dt]) for dt in sampled_roll]
        roll_beta = [
            float(diag.rolling_beta.loc[dt]) if dt in diag.rolling_beta.index else 0.0
            for dt in sampled_roll
        ]
    else:
        roll_dates, roll_sharpe, roll_vol, roll_beta = [], [], [], []

    return {
        "primary_benchmark": {
            "name": diag.primary_benchmark.name,
            "label": diag.primary_benchmark.label,
            "ticker": diag.primary_benchmark.ticker,
            "total_return": float(diag.primary_benchmark.metrics.total_return),
            "annual_return": float(diag.primary_benchmark.metrics.annual_return),
            "volatility_annual": float(diag.primary_benchmark.metrics.volatility_annual),
            "sharpe_ratio": float(diag.primary_benchmark.metrics.sharpe_ratio),
            "max_drawdown": float(diag.primary_benchmark.metrics.max_drawdown),
            "points": _align_points_to_dates(diag.primary_benchmark.equity_curve, chart_dates),
        },
        "equal_weight_benchmark": {
            "name": diag.equal_weight_benchmark.name,
            "label": diag.equal_weight_benchmark.label,
            "total_return": float(diag.equal_weight_benchmark.metrics.total_return),
            "annual_return": float(diag.equal_weight_benchmark.metrics.annual_return),
            "volatility_annual": float(diag.equal_weight_benchmark.metrics.volatility_annual),
            "sharpe_ratio": float(diag.equal_weight_benchmark.metrics.sharpe_ratio),
            "max_drawdown": float(diag.equal_weight_benchmark.metrics.max_drawdown),
            "points": _align_points_to_dates(diag.equal_weight_benchmark.equity_curve, chart_dates),
        },
        "active_vs_primary": _serialize_active_metrics(diag.active_vs_primary),
        "active_vs_equal_weight": _serialize_active_metrics(diag.active_vs_equal_weight),
        "tail": {
            "skewness": float(diag.tail.skewness),
            "excess_kurtosis": float(diag.tail.excess_kurtosis),
            "cvar_95": float(diag.tail.cvar_95),
            "cvar_99": float(diag.tail.cvar_99),
            "ulcer_index": float(diag.tail.ulcer_index),
            "positive_days_pct": float(diag.tail.positive_days_pct),
        },
        "attribution": {
            "gross_total_return": float(diag.attribution.gross_total_return),
            "net_total_return": float(diag.attribution.net_total_return),
            "gross_annual_return": float(diag.attribution.gross_annual_return),
            "net_annual_return": float(diag.attribution.net_annual_return),
            "cost_drag_total": float(diag.attribution.cost_drag_total),
            "cost_drag_annual_bps": float(diag.attribution.cost_drag_annual_bps),
            "avg_invested_weight": float(diag.attribution.avg_invested_weight),
            "avg_cash_weight": float(diag.attribution.avg_cash_weight),
            "min_invested_weight": float(diag.attribution.min_invested_weight),
            "max_invested_weight": float(diag.attribution.max_invested_weight),
        },
        "drawdown_points": _align_points_to_dates(diag.drawdown_series, chart_dates),
        "top_drawdowns": [
            {
                "peak_date": str(ep.peak_date),
                "trough_date": str(ep.trough_date),
                "recovery_date": str(ep.recovery_date) if ep.recovery_date is not None else None,
                "depth": float(ep.depth),
                "duration_days": int(ep.duration_days),
                "recovery_days": int(ep.recovery_days) if ep.recovery_days is not None else None,
            }
            for ep in diag.top_drawdowns
        ],
        "rolling": {
            "window": int(diag.rolling_window),
            "dates": roll_dates,
            "sharpe": roll_sharpe,
            "vol": roll_vol,
            "beta": roll_beta,
        },
        "monthly_returns": {
            str(yr): {mo: float(val) for mo, val in months.items()}
            for yr, months in diag.monthly_returns.items()
        },
    }


class JobManager:
    """Thread-safe manager for scheduling and tracking asynchronous research tasks."""

    _instance: JobManager | None = None
    _lock = threading.Lock()

    def __init__(self, max_workers: int = 4) -> None:
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="nifty_quant_worker")
        self.jobs: dict[str, BacktestJob] = {}
        self._jobs_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> JobManager:
        """Singleton accessor for the global JobManager instance."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = JobManager()
            return cls._instance

    def submit_job(self, overrides: list[str]) -> BacktestJob:
        """Create and submit a backtest job to the worker pool."""
        job_id = str(uuid.uuid4())
        job = BacktestJob(
            job_id=job_id,
            created_at=time.time(),
            status=JobStatus.QUEUED,
            progress=0.0,
            status_message="Job queued in worker pool...",
            overrides=overrides,
            job_type="backtest",
        )
        with self._jobs_lock:
            self.jobs[job_id] = job
            self._prune_old_jobs()

        self.executor.submit(self._execute_job, job_id)
        return job

    def submit_signal_comparison_job(self, params: dict[str, Any]) -> BacktestJob:
        """Create and submit an asynchronous cross-signal comparison job."""
        job_id = str(uuid.uuid4())
        job = BacktestJob(
            job_id=job_id,
            created_at=time.time(),
            status=JobStatus.QUEUED,
            progress=0.0,
            status_message="Signal comparison job queued...",
            overrides=[],
            job_type="signal_compare",
            compare_params=dict(params),
        )
        with self._jobs_lock:
            self.jobs[job_id] = job
            self._prune_old_jobs()

        self.executor.submit(self._execute_signal_comparison_job, job_id)
        return job

    def get_job(self, job_id: str) -> BacktestJob | None:
        """Retrieve a job by its unique identifier."""
        with self._jobs_lock:
            return self.jobs.get(job_id)

    def add_listener(self, job_id: str, callback: Callable[[dict[str, Any]], None]) -> bool:
        """Attach a notification callback listener to a specific job."""
        with self._jobs_lock:
            job = self.jobs.get(job_id)
            if job is None:
                return False
            job.listeners.add(callback)
            return True

    def remove_listener(self, job_id: str, callback: Callable[[dict[str, Any]], None]) -> None:
        """Remove a notification callback listener from a job."""
        with self._jobs_lock:
            job = self.jobs.get(job_id)
            if job:
                job.listeners.discard(callback)

    def _notify_listeners(self, job: BacktestJob) -> None:
        """Broadcast updated job dictionary payload to all registered listeners."""
        payload = self.to_dict(job)
        with self._jobs_lock:
            listeners_copy = list(job.listeners)
        for listener in listeners_copy:
            try:
                listener(payload)
            except Exception:
                logger.exception("Job listener failed for job %s", job.job_id)

    def _execute_job(self, job_id: str) -> None:
        """Worker thread entry point executing the backtest pipeline."""
        with self._jobs_lock:
            job = self.jobs.get(job_id)
        if job is None:
            return

        job.status = JobStatus.RUNNING
        job.progress = 0.02
        job.status_message = "Starting background backtest runner..."
        self._notify_listeners(job)

        def progress_cb(pct: float, message: str) -> None:
            job.progress = min(max(pct, 0.0), 0.99)
            job.status_message = message
            self._notify_listeners(job)

        try:
            snapshot = build_backtest_snapshot(
                cfg=job.overrides,
                progress_callback=progress_cb,
            )
            job.snapshot = snapshot
            job.status = JobStatus.COMPLETED
            job.progress = 1.0
            job.status_message = "Backtest execution completed successfully."
        except Exception as exc:
            job.status = JobStatus.FAILED
            job.progress = 1.0
            job.error = str(exc)
            job.status_message = f"Backtest failed: {exc}"
        finally:
            self._notify_listeners(job)

    def _execute_signal_comparison_job(self, job_id: str) -> None:
        """Worker thread entry point executing cross-signal IC & correlation comparison."""
        with self._jobs_lock:
            job = self.jobs.get(job_id)
        if job is None:
            return

        job.status = JobStatus.RUNNING
        job.progress = 0.05
        job.status_message = "Running cross-signal analysis..."
        self._notify_listeners(job)

        def progress_cb(pct: float, message: str) -> None:
            job.progress = min(max(pct, 0.0), 0.99)
            job.status_message = message
            self._notify_listeners(job)

        try:
            params = job.compare_params or {}
            comparison = compare_signals(
                strategies=params.get("strategies"),
                start_date=params.get("start_date", "2022-01-01"),
                end_date=params.get("end_date"),
                sample_every=int(params.get("sample_every", 21)),
                primary_horizon=int(params.get("primary_horizon", 21)),
                progress_callback=progress_cb,
            )
            job.signal_comparison = comparison
            job.status = JobStatus.COMPLETED
            job.progress = 1.0
            job.status_message = "Cross-signal comparison completed."
        except Exception as exc:
            job.status = JobStatus.FAILED
            job.progress = 1.0
            job.error = str(exc)
            job.status_message = f"Signal comparison failed: {exc}"
        finally:
            self._notify_listeners(job)

    def _prune_old_jobs(self, max_keep: int = 50) -> None:
        """Maintain memory footprint by pruning oldest jobs when exceeding max_keep."""
        if len(self.jobs) > max_keep:
            sorted_keys = sorted(self.jobs.keys(), key=lambda k: self.jobs[k].created_at)
            for k in sorted_keys[: len(self.jobs) - max_keep]:
                del self.jobs[k]

    def to_dict(self, job: BacktestJob) -> dict[str, Any]:
        """Serialize job state and results into a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "job_id": job.job_id,
            "created_at": job.created_at,
            "status": job.status.value,
            "progress": round(job.progress, 3),
            "status_message": job.status_message,
            "error": job.error,
            "job_type": job.job_type,
        }

        if job.snapshot is not None:
            snapshot = job.snapshot
            audit = snapshot.data_audit
            audit_payload = (
                {
                    "requested_start": str(audit.requested_start),
                    "effective_eval_start": str(audit.effective_eval_start) if audit.effective_eval_start else None,
                    "effective_eval_end": str(audit.effective_eval_end) if audit.effective_eval_end else None,
                    "timeline_earliest_date": str(audit.timeline_earliest_date) if audit.timeline_earliest_date else None,
                    "pre_timeline_warning": audit.pre_timeline_warning,
                    "expected_count": len(audit.expected_symbols),
                    "loaded_count": len(audit.loaded_symbols),
                    "missing_symbols": list(audit.missing_symbols),
                    "dropped_symbols": list(audit.dropped_symbols),
                    "stale_price_fills": audit.stale_price_fills,
                    "execution_timing": audit.execution_timing,
                    "warnings": list(audit.warnings),
                }
                if audit is not None
                else None
            )
            chart_dates = [str(pt["date"]) for pt in snapshot.chart_points]
            portfolio_cfg = snapshot.config.get("portfolio") or {}
            portfolio_method = str(portfolio_cfg.get("method", "inverse_vol"))
            raw_temp = portfolio_cfg.get("temperature")
            if raw_temp is None and portfolio_method == "signal_tilted":
                raw_temp = getattr(getattr(snapshot.strategy, "portfolio", None), "temperature", None)
            portfolio_temperature = (
                float(raw_temp)
                if portfolio_method == "signal_tilted" and raw_temp is not None
                else None
            )
            total_invested_weight = float(sum(h["weight"] for h in snapshot.holdings))
            cash_weight = max(0.0, 1.0 - total_invested_weight)
            signal_label = str(getattr(snapshot.strategy, "signal_label", "SIGNAL SCORE"))
            signal_format = str(getattr(snapshot.strategy, "signal_format", "percent"))

            data["snapshot"] = {
                "strategy_name": snapshot.config.get("strategy", {}).get("name", "multi_factor"),
                "portfolio_method": portfolio_method,
                "portfolio_temperature": portfolio_temperature,
                "signal_label": signal_label,
                "signal_format": signal_format,
                "total_invested_weight": total_invested_weight,
                "cash_weight": cash_weight,
                "metrics": {
                    "total_return": float(snapshot.metrics.total_return),
                    "annual_return": float(snapshot.metrics.annual_return),
                    "volatility_annual": float(snapshot.metrics.volatility_annual),
                    "downside_volatility_annual": float(snapshot.metrics.downside_volatility_annual),
                    "sharpe_ratio": float(snapshot.metrics.sharpe_ratio),
                    "sortino_ratio": float(snapshot.metrics.sortino_ratio),
                    "max_drawdown": float(snapshot.metrics.max_drawdown),
                    "calmar_ratio": (
                        float(snapshot.metrics.calmar_ratio)
                        if snapshot.metrics.calmar_ratio is not None
                        else None
                    ),
                    "risk_free_rate": float(snapshot.metrics.risk_free_rate),
                    "annualized_turnover": float(snapshot.metrics.annualized_turnover),
                    "days_traded": len(snapshot.result.returns),
                },
                "data_audit": audit_payload,
                "signal_diagnostics": (
                    _serialize_signal_diagnostics(snapshot.signal_diagnostics)
                    if snapshot.signal_diagnostics is not None
                    else None
                ),
                "diagnostics": (
                    _serialize_diagnostics(snapshot.diagnostics, chart_dates)
                    if snapshot.diagnostics is not None
                    else None
                ),
                "chart_path": snapshot.chart_path,
                "chart_points": snapshot.chart_points,
                "chart_min": snapshot.chart_min,
                "chart_max": snapshot.chart_max,
                "equity_end": (
                    float(snapshot.result.equity_curve.iloc[-1])
                    if not snapshot.result.equity_curve.empty
                    else 0.0
                ),
                "holdings": [
                    {
                        **holding,
                        "forecast": snapshot.forecasts.get(holding["symbol"]),
                    }
                    for holding in snapshot.holdings
                ],
                "recent_trades": snapshot.recent_trades,
                "start_date": (
                    str(audit.effective_eval_start)
                    if audit is not None and audit.effective_eval_start is not None
                    else str(snapshot.start_date)
                ),
                "end_date": (
                    str(audit.effective_eval_end)
                    if audit is not None and audit.effective_eval_end is not None
                    else (str(snapshot.end_date) if snapshot.end_date else "present")
                ),
            }

        if job.signal_comparison is not None:
            cmp = job.signal_comparison
            labels = list(cmp.correlation_matrix.index)
            values = [
                [float(cmp.correlation_matrix.loc[r, c]) for c in labels]
                for r in labels
            ]
            data["signal_comparison"] = {
                "signals": {
                    name: _serialize_signal_diagnostics(sd)
                    for name, sd in cmp.diagnostics_by_signal.items()
                },
                "correlation_matrix": {
                    "labels": labels,
                    "values": values,
                },
            }

        return data
