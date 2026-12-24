"""Entry point for the Nifty-Quant investment advisor.

Runs the configured strategy on the current NIFTY 50 universe and prints
ranked buy recommendations. All parameters (strategy, universe, dates,
capital) are driven by the Hydra config under conf/. Pass Hydra dotlist
overrides as CLI arguments, e.g.::

    python main.py strategy=arima backtest.start_date=2023-01-01

The ranking is driven by each strategy's signal score (the actual selection signal).
"""

from __future__ import annotations

from datetime import date
import sys
import time

from dateutil.relativedelta import relativedelta
from omegaconf import OmegaConf
import pandas as pd

from nifty_quant.application.backtest_runner import build_backtest_snapshot, load_config
from nifty_quant.domain.strategies.registry import build_strategy
from nifty_quant.domain.strategies.base import Strategy
from nifty_quant.infrastructure.data.cached_price_repository import CachedPriceRepository
from nifty_quant.infrastructure.data.yahoo_price_repository import YahooPriceRepository


# ── Display helpers ───────────────────────────────────────────────────────────

def _bar(value: float, max_value: float, width: int = 16) -> str:
    """Render an ASCII bar scaled relative to the max value in the column."""
    if max_value <= 0:
        return "-" * width
    filled = max(0, min(round((value / max_value) * width), width))
    return "#" * filled + "-" * (width - filled)


def _compute_signal_scores(
    strategy: Strategy,
    prices: pd.DataFrame,
    daily_returns: pd.DataFrame,
    as_of: pd.Timestamp,
) -> dict[str, float]:
    """Compute recommendation signals and preserve failures for the caller."""
    try:
        return strategy.compute_signals(
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of,
        )
    except Exception as exc:
        raise RuntimeError("Failed to compute recommendation signals.") from exc


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    """Execute the stock advisor workflow and print ranked recommendations."""
    # Read Hydra dotlist overrides straight from the command line.
    # Always run to today unless the caller passes backtest.end_date explicitly.
    overrides = sys.argv[1:]
    if not any(o.startswith("backtest.end_date=") for o in overrides):
        overrides = list(overrides) + ["backtest.end_date=null"]

    # Load config once; pass the DictConfig object through to avoid a second
    # Hydra initialisation inside build_backtest_snapshot.
    cfg = load_config(overrides)
    config = OmegaConf.to_container(cfg, resolve=True)

    today = date.today()
    print()
    print("=" * 72)
    print("  NIFTY-QUANT  --  STOCK ADVISOR")
    print(f"  As of: {today}")
    print("=" * 72)
    print()
    print("Fetching latest price data and running strategy...")
    print()

    t0 = time.perf_counter()
    snapshot = build_backtest_snapshot(cfg)
    elapsed = time.perf_counter() - t0

    holdings = snapshot.holdings  # list[dict], sorted by weight descending

    if not holdings:
        print("WARNING: No holdings generated -- check date range or data source.")
        return

    # ── Read strategy params from Hydra config ────────────────────────────────

    strategy_cfg = config.get("strategy", {})
    strategy_name = str(strategy_cfg.get("name", "momentum_12_1"))

    universe_cfg = config.get("universe", {})
    backtest_cfg = config.get("backtest", {})
    initial_capital = float(backtest_cfg.get("initial_capital", 1_000_000))

    selected_symbols = [h["symbol"] for h in holdings]

    # ── Build the ranked table from backtest engine signals (no redundant re-fetch) ──

    strategy = snapshot.strategy or build_strategy(strategy_cfg)
    signal_scores = dict(snapshot.forecasts)

    if not signal_scores:
        fetch_from = today - relativedelta(months=14)
        data_cfg = config.get("data", {})
        raw_repo = YahooPriceRepository()
        if bool(data_cfg.get("use_cache", True)):
            cache_dir = str(data_cfg.get("cache_dir", "data/cache"))
            force_refresh = bool(data_cfg.get("force_refresh", False))
            repo = CachedPriceRepository(
                upstream=raw_repo,
                cache_dir=cache_dir,
                force_refresh=force_refresh,
            )
        else:
            repo = raw_repo

        price_data = repo.get_prices(
            symbols=selected_symbols, start_date=fetch_from, end_date=today
        )
        aligned = [df["adj_close"].rename(sym) for sym, df in price_data.items() if "adj_close" in df.columns]
        prices = pd.concat(aligned, axis=1) if aligned else pd.DataFrame()
        daily_returns = prices.pct_change(fill_method=None).dropna(how="all")

        as_of_ts = pd.Timestamp(today)
        signal_scores = _compute_signal_scores(
            strategy=strategy,
            prices=prices,
            daily_returns=daily_returns,
            as_of=as_of_ts,
        )

    if not signal_scores:
        print(
            f"No actionable signals were generated by {strategy_name} "
            "for the selected data and date range."
        )
        return

    signal_label = getattr(strategy, "signal_label", "SIGNAL SCORE")
    rank_note = getattr(strategy, "rank_note", f"Ranked by {strategy_name} signal score.")
    holdings_sorted = sorted(
        holdings,
        key=lambda h: signal_scores.get(h["symbol"], float("-inf")),
        reverse=True,
    )
    holding_scores = [signal_scores[h["symbol"]] for h in holdings_sorted if h["symbol"] in signal_scores]
    max_score = max(holding_scores) if holding_scores else max(signal_scores.values())

    # ── Buy recommendations table ─────────────────────────────────────────────

    print("=" * 72)
    print(f"  BUY RECOMMENDATIONS  (strategy: {strategy_name})")
    print(f"  {rank_note}")
    print("=" * 72)

    print(
        f"  {'RANK':<5} {'SYMBOL':<14} {signal_label:>11}  "
        f"{'BAR':<18} {'WEIGHT':>7}"
    )
    print("-" * 72)
    for rank, h in enumerate(holdings_sorted, start=1):
        sym = h["symbol"]
        weight = h["percent"]
        score = signal_scores.get(sym)
        if score is not None:
            score_str = f"{score:>+.2%}"
            bar = _bar(score, max_score)
        else:
            score_str = "  n/a"
            bar = "-" * 16
        print(f"  {rank:<5} {sym:<14} {score_str:>11}  {bar:<18} {weight:>6.2f}%")

    print("=" * 72)

    # ── Portfolio summary ─────────────────────────────────────────────────────

    total_invested = sum(h["weight"] for h in holdings)
    audit = snapshot.data_audit

    print()
    print("  PORTFOLIO SUMMARY")
    print("-" * 44)
    print(f"  Strategy          : {strategy_name}")
    if snapshot.universe and snapshot.universe.is_dynamic:
        active_today = len(snapshot.universe.get_constituents(date.today()))
        tag = (
            "[Pre-2019 Projected]"
            if audit and audit.pre_timeline_warning
            else "[Survivorship Bias-Free]"
        )
        print(f"  Universe          : {snapshot.universe.name} {tag}")
        print(f"  Constituents      : {active_today} active today ({len(snapshot.symbols)} total historical in period)")
    else:
        print(f"  Universe          : {len(snapshot.symbols)} symbols (static snapshot)")
    if audit is not None:
        print(f"  Data coverage     : {len(audit.loaded_symbols)}/{len(audit.expected_symbols)} constituents loaded")
        print(f"  Execution timing  : {audit.execution_timing}")
    print(f"  Initial capital   : Rs {initial_capital:,.0f}")
    print(f"  Stocks selected   : {len(holdings)}")
    print(f"  Capital deployed  : {total_invested:.1%}  (remainder is cash buffer + vol scaling)")

    # ── Historical performance -- all available metrics from PerformanceMetrics

    print()
    print("  HISTORICAL PERFORMANCE  (backtest)")
    print("-" * 44)
    m = snapshot.metrics
    print(f"  Total return      : {m.total_return:>+.2%}")
    print(f"  Annual return     : {m.annual_return:>+.2%}")
    print(f"  Annual volatility : {m.volatility_annual:>8.2%}")
    print(f"  Downside vol      : {m.downside_volatility_annual:>8.2%}")
    print(f"  Max drawdown      : {m.max_drawdown:>+.2%}")
    print(f"  Sharpe ratio      : {m.sharpe_ratio:>8.2f}  (Rf = {m.risk_free_rate:.2%})")
    print(f"  Sortino ratio     : {m.sortino_ratio:>8.2f}")
    if m.calmar_ratio is not None:
        print(f"  Calmar ratio      : {m.calmar_ratio:>8.2f}")
    print(f"  Turnover (p.a.)   : {m.annualized_turnover:>8.2%}")

    # Evaluation period (warmup already excluded)
    print()
    period_start = audit.effective_eval_start if audit and audit.effective_eval_start else snapshot.start_date
    period_end = audit.effective_eval_end if audit and audit.effective_eval_end else (snapshot.end_date or date.today())
    print(f"  Evaluation period : {period_start}  ->  {period_end}")
    print(f"  Observations      : {len(snapshot.result.returns):>6,} trading days")

    if audit and audit.warnings:
        print()
        print("  DATA INTEGRITY WARNINGS")
        print("-" * 44)
        for warning in audit.warnings:
            print(f"  ! {warning}")

    # ── Recent rebalances from snapshot.recent_trades ─────────────────────────

    if snapshot.recent_trades:
        print()
        print("  RECENT REBALANCES")
        print("-" * 30)
        print(f"  {'DATE':<12}  {'TURNOVER':>10}")
        print("-" * 30)
        for trade in snapshot.recent_trades:
            print(f"  {trade['date']:<12}  {trade['turnover']:>10.4f}")

    print()
    print(f"  Analysis completed in {elapsed:.1f}s")
    print()
    print("  DISCLAIMER: For educational and research purposes only.")
    print("  Past performance is not indicative of future results.")
    print("  This is not financial advice.")
    print()


if __name__ == "__main__":
    main()
