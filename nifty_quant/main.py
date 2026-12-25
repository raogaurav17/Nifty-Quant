"""Entry point for the Nifty-Quant backtest CLI."""

from __future__ import annotations

from argparse import ArgumentParser
import time

from nifty_quant.application.backtest_runner import build_backtest_snapshot


def main() -> None:
    """CLI runner executing backtest and displaying formatted console metrics."""
    parser = ArgumentParser(
        description="Run the Nifty-Quant backtest. Pass Hydra dotlist overrides as args.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        help="Hydra dotlist overrides (e.g. strategy=low_vol backtest.start_date=2023-01-01)",
    )
    args = parser.parse_args()

    start_time = time.perf_counter()
    snapshot = build_backtest_snapshot(args.overrides)
    duration = time.perf_counter() - start_time

    audit = snapshot.data_audit
    port_cfg = snapshot.config.get("portfolio") or {}
    strat_cfg = snapshot.config.get("strategy") or {}
    print("=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"Strategy / Portfolio:{strat_cfg.get('name', 'unknown'):>15} / {port_cfg.get('method', 'inverse_vol')}")
    print(f"Initial capital:     ₹{snapshot.initial_capital:>15,.2f}")
    print(f"End equity:          ₹{snapshot.result.equity_curve.iloc[-1]:>15,.2f}")
    if audit is not None:
        print(f"Evaluation period:   {audit.effective_eval_start} -> {audit.effective_eval_end}")
        print(f"Execution timing:    {audit.execution_timing:>16}")
        print(f"Constituents loaded: {len(audit.loaded_symbols)}/{len(audit.expected_symbols)}")
    print()
    print(f"Total return:        {snapshot.metrics.total_return:>15.2%}")
    print(f"Annual return:       {snapshot.metrics.annual_return:>15.2%}")
    print(f"Annual volatility:   {snapshot.metrics.volatility_annual:>15.2%}")
    print(f"Downside volatility: {snapshot.metrics.downside_volatility_annual:>15.2%}")
    print()
    print(f"Sharpe ratio:        {snapshot.metrics.sharpe_ratio:>15.4f}  (Rf = {snapshot.metrics.risk_free_rate:.2%})")
    print(f"Sortino ratio:       {snapshot.metrics.sortino_ratio:>15.4f}")
    print(f"Max drawdown:        {snapshot.metrics.max_drawdown:>15.2%}")
    if snapshot.metrics.calmar_ratio is not None:
        print(f"Calmar ratio:        {snapshot.metrics.calmar_ratio:>15.4f}")
    print(f"Turnover (p.a.):     {snapshot.metrics.annualized_turnover:>15.2%}")
    if snapshot.diagnostics is not None:
        act = snapshot.diagnostics.active_vs_primary
        act_ew = snapshot.diagnostics.active_vs_equal_weight
        attr = snapshot.diagnostics.attribution
        print()
        print(f"Benchmark:           {act.benchmark_label}")
        print(f"Alpha / Beta:        {act.alpha_annual:>+9.2%} p.a. / {act.beta:.2f}")
        print(f"Info Ratio / TE:     {act.information_ratio:>+9.4f} / {act.tracking_error_annual:.2%}")
        if act_ew.active_share is not None:
            print(f"Active Share (EW):   {act_ew.active_share:>15.2%}")
        print(f"Cost drag / Cash:    {attr.cost_drag_annual_bps:>7.1f} bps/yr / {attr.avg_cash_weight:.1%} cash")
    if snapshot.signal_diagnostics is not None and snapshot.signal_diagnostics.n_rebalances > 0:
        sd = snapshot.signal_diagnostics
        primary_ic = next((h for h in sd.ic_by_horizon if h.horizon_days == sd.primary_horizon), None)
        if primary_ic is not None:
            print(f"Signal IC ({sd.primary_horizon}d):     {primary_ic.mean_rank_ic:>+9.4f} (ICIR {primary_ic.rank_icir:+.3f})")
        print(f"Q5-Q1 Spread (ann):  {sd.long_short_spread_annual:>+15.2%} (mono {sd.quintile_monotonicity:+.2f})")
    print()
    print(f"Observations:        {len(snapshot.result.returns):>15,} trading days")
    print(f"Time taken:          {duration:>14.2f}s")
    if audit and audit.warnings:
        print("-" * 60)
        print("DATA AUDIT WARNINGS:")
        for w in audit.warnings:
            print(f"  ! {w}")
    print("=" * 60)


if __name__ == "__main__":
    main()


