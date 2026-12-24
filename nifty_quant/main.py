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
    print("=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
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


