"""Tests for the Hydra-free nifty_quant.research Python API."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nifty_quant.research import analyze_signal, compare_signals, run_backtest
from tests.domain.fakes import FakePriceRepository


class _PartialFakeRepo(FakePriceRepository):
    def get_prices(self, symbols, start_date, end_date=None):
        return {s: self.data[s] for s in symbols if s in self.data}


@pytest.fixture
def synthetic_research_env(tmp_path: Path):
    """Build a 10-stock synthetic universe + timeline + 260-day price repository."""
    rng = np.random.default_rng(123)
    dates = pd.date_range("2022-01-03", periods=260, freq="B")
    symbols = [f"STK{i}.NS" for i in range(10)]

    data: dict[str, pd.DataFrame] = {}
    market = rng.normal(0.0004, 0.009, size=260)
    for idx, sym in enumerate(symbols):
        drift = -0.0004 + idx * 0.00025
        vol = 0.006 + idx * 0.0015
        ret = drift + (0.6 + 0.05 * idx) * market + rng.normal(0.0, vol, size=260)
        close = 100.0 * np.cumprod(1.0 + ret)
        data[sym] = pd.DataFrame(
            {
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "adj_close": close,
                "volume": np.full(260, 100_000.0),
            },
            index=dates,
        )

    # Also add NIFTYBEES.NS benchmark series
    bench_close = 200.0 * np.cumprod(1.0 + market)
    data["NIFTYBEES.NS"] = pd.DataFrame(
        {"adj_close": bench_close, "volume": np.full(260, 500_000.0)},
        index=dates,
    )

    timeline = {
        "name": "test_uni",
        "baseline_date": "2023-01-01",
        "baseline_constituents": symbols,
        "reconstitutions": [
            {"effective_date": "2022-01-03", "added": [], "removed": []}
        ],
    }
    tl_path = tmp_path / "timeline.json"
    tl_path.write_text(json.dumps(timeline), encoding="utf-8")
    return _PartialFakeRepo(data), str(tl_path)


def test_run_backtest_api_populates_diagnostics_and_signals(synthetic_research_env):
    repo, tl_path = synthetic_research_env
    snap = run_backtest(
        strategy="momentum_12_1",
        portfolio="risk_parity",
        benchmark="niftybees",
        start_date="2022-06-01",
        end_date="2022-12-30",
        rebalance_every=15,
        strategy_params={"lookback_days": 40, "skip_recent_days": 5},
        portfolio_params={"top_k": 5, "buffer_k": 7, "vol_lookback_days": 30},
        timeline_file=tl_path,
        price_repo=repo,
    )

    assert snap.metrics.total_return is not None
    assert snap.signal_diagnostics is not None
    assert snap.signal_diagnostics.n_rebalances >= 5
    assert snap.diagnostics is not None
    assert snap.diagnostics.primary_benchmark.name == "niftybees"
    assert snap.diagnostics.equal_weight_benchmark.name == "equal_weight"
    assert snap.diagnostics.active_vs_equal_weight.active_share is not None
    assert snap.diagnostics.attribution.avg_invested_weight > 0.0
    assert len(snap.diagnostics.monthly_returns) >= 1


def test_run_backtest_falls_back_to_equal_weight_when_benchmark_missing(synthetic_research_env):
    repo, tl_path = synthetic_research_env
    repo.data.pop("NIFTYBEES.NS", None)

    snap = run_backtest(
        strategy="low_vol",
        portfolio="equal_weight",
        benchmark="niftybees",
        start_date="2022-06-01",
        end_date="2022-12-30",
        strategy_params={"lookback_days": 40},
        portfolio_params={"top_k": 5, "vol_lookback_days": 30},
        timeline_file=tl_path,
        price_repo=repo,
    )

    assert snap.diagnostics is not None
    assert snap.diagnostics.primary_benchmark.name == "equal_weight"
    assert snap.data_audit is not None
    assert any("falling back" in w.lower() for w in snap.data_audit.warnings)


def test_analyze_and_compare_signals_api(synthetic_research_env):
    repo, tl_path = synthetic_research_env

    diag = analyze_signal(
        strategy="low_vol",
        start_date="2022-06-01",
        end_date="2022-12-30",
        sample_every=15,
        primary_horizon=15,
        horizons=(1, 5, 15),
        strategy_params={"lookback_days": 40},
        timeline_file=tl_path,
        price_repo=repo,
    )
    assert diag.signal_name == "low_vol"
    assert diag.n_rebalances >= 5
    assert len(diag.quintiles) == 5

    cmp = compare_signals(
        strategies=["momentum_12_1", "low_vol", "arima"],
        start_date="2022-06-01",
        end_date="2022-12-30",
        sample_every=15,
        primary_horizon=15,
        horizons=(1, 5, 15),
        strategy_params_map={
            "momentum_12_1": {"lookback_days": 40, "skip_recent_days": 5},
            "low_vol": {"lookback_days": 40},
            "arima": {"fit_window": 40, "arima_p": 2},
        },
        timeline_file=tl_path,
        price_repo=repo,
    )
    assert set(cmp.diagnostics_by_signal.keys()) == {"momentum_12_1", "low_vol", "arima"}
    assert cmp.correlation_matrix.shape == (3, 3)
    assert np.allclose(np.diag(cmp.correlation_matrix.to_numpy()), 1.0)


def test_run_backtest_defaults_to_multi_factor(synthetic_research_env):
    import inspect

    repo, tl_path = synthetic_research_env
    assert inspect.signature(run_backtest).parameters["strategy"].default == "multi_factor"
    assert inspect.signature(analyze_signal).parameters["strategy"].default == "multi_factor"

    snap = run_backtest(
        portfolio="inverse_vol",
        benchmark="niftybees",
        start_date="2022-06-01",
        end_date="2022-12-30",
        rebalance_every=15,
        strategy_params={
            "momentum_lookback": 40,
            "skip_recent_days": 5,
            "reversion_lookback": 5,
            "low_vol_lookback": 40,
        },
        portfolio_params={"top_k": 5, "vol_lookback_days": 30},
        timeline_file=tl_path,
        price_repo=repo,
    )
    assert snap.config["strategy"]["name"] == "multi_factor"
    assert snap.metrics.total_return is not None
    assert snap.signal_diagnostics is not None
    assert snap.signal_diagnostics.signal_name == "multi_factor"

    sig_diag = analyze_signal(
        start_date="2022-06-01",
        end_date="2022-12-30",
        sample_every=15,
        primary_horizon=15,
        horizons=(1, 5, 15),
        strategy_params={
            "momentum_lookback": 40,
            "skip_recent_days": 5,
            "reversion_lookback": 5,
            "low_vol_lookback": 40,
        },
        timeline_file=tl_path,
        price_repo=repo,
    )
    assert sig_diag.signal_name == "multi_factor"
    assert sig_diag.n_rebalances >= 5


def test_resolve_price_repo_forwards_symbol_aliases():
    from nifty_quant.research.api import _resolve_price_repo

    aliases = {"LTIM.NS": "LTM.NS"}
    repo = _resolve_price_repo(
        use_cache=False,
        cache_dir="data/cache",
        force_refresh=False,
        price_repo=None,
        symbol_aliases=aliases,
        unavailable_symbols={"HDFC.NS": "merged"},
    )
    assert getattr(repo.upstream, "symbol_aliases", None) == aliases
    assert repo.upstream.unavailable_symbols == {"HDFC.NS": "merged"}
