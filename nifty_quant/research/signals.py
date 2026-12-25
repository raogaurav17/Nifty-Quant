"""Standalone Signal Lab CLI: IC decay, quintile spreads, and cross-signal correlations."""

from __future__ import annotations

import argparse

from nifty_quant.domain.signals import SignalDiagnostics
from nifty_quant.domain.strategies.registry import available_strategies
from nifty_quant.research.api import analyze_signal, compare_signals


def _print_single_report(diag: SignalDiagnostics) -> None:
    sep = "=" * 74
    sub = "-" * 74
    print(f"\n{sep}")
    print(f"  SIGNAL LAB REPORT  --  {diag.signal_name}")
    print(f"  Primary horizon: {diag.primary_horizon}d  |  Sampled dates: {diag.n_rebalances}")
    print(sep)

    print("\n  IC DECAY ACROSS FORWARD HORIZONS")
    print(sub)
    print(
        f"  {'HORIZON':<9} {'RANK IC':>9} {'ICIR':>8} {'T-STAT':>8} "
        f"{'HIT RATE':>10} {'PEARSON':>9} {'N':>5}"
    )
    print(sub)
    for row in diag.ic_by_horizon:
        marker = "*" if row.horizon_days == diag.primary_horizon else " "
        print(
            f" {marker}{row.horizon_days:<7d}d {row.mean_rank_ic:>+9.4f} {row.rank_icir:>+8.3f} "
            f"{row.rank_ic_tstat:>+8.2f} {row.hit_rate:>9.1%} {row.mean_pearson_ic:>+9.4f} {row.n_periods:>5d}"
        )

    print(f"\n  QUINTILE SPREADS ({diag.primary_horizon}d holding horizon)")
    print(sub)
    print(f"  {'BUCKET':<12} {'MEAN PERIOD':>13} {'ANNUALIZED':>12} {'AVG NAMES':>11}")
    print(sub)
    for q in diag.quintiles:
        print(
            f"  {q.label:<12} {q.mean_period_return:>+12.2%} {q.annualized_return:>+11.2%} {q.avg_count:>11.1f}"
        )
    print(sub)
    print(f"  Q5 - Q1 Spread (annualized) : {diag.long_short_spread_annual:>+.2%}")
    print(f"  Quintile Monotonicity       : {diag.quintile_monotonicity:>+.3f}")
    print(f"  Rank Autocorrelation (lag1) : {diag.mean_rank_autocorrelation:>+.3f}")
    print(f"{sep}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nifty-Quant Standalone Signal Lab CLI")
    parser.add_argument("--strategy", default="momentum_12_1", help="Alpha strategy name")
    parser.add_argument("--compare", action="store_true", help="Compare all registered alpha signals")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help="Optional subset of strategies for --compare",
    )
    parser.add_argument("--start", default="2022-01-01", help="Evaluation start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Optional evaluation end date (YYYY-MM-DD)")
    parser.add_argument("--sample-every", type=int, default=21, help="Trading days between signal samples")
    parser.add_argument("--horizon", type=int, default=21, help="Primary forward return horizon in trading days")
    parser.add_argument("--quantiles", type=int, default=5, help="Number of cross-sectional quantile buckets")
    args = parser.parse_args()

    if args.compare:
        names = args.strategies or available_strategies()
        cmp = compare_signals(
            strategies=names,
            start_date=args.start,
            end_date=args.end,
            sample_every=args.sample_every,
            primary_horizon=args.horizon,
            n_quantiles=args.quantiles,
        )
        sep = "=" * 78
        sub = "-" * 78
        print(f"\n{sep}")
        print(f"  CROSS-SIGNAL COMPARISON  ({args.start} -> {args.end or 'present'} | {args.horizon}d horizon)")
        print(sep)
        print(
            f"  {'SIGNAL':<15} {'RANK IC':>9} {'ICIR':>8} {'HIT':>7} "
            f"{'Q5-Q1 ANN':>11} {'MONO':>7} {'AUTOCORR':>9}"
        )
        print(sub)
        for name, diag in cmp.diagnostics_by_signal.items():
            primary = next(
                (h for h in diag.ic_by_horizon if h.horizon_days == diag.primary_horizon),
                None,
            )
            ic_val = primary.mean_rank_ic if primary else 0.0
            icir_val = primary.rank_icir if primary else 0.0
            hit_val = primary.hit_rate if primary else 0.0
            print(
                f"  {name:<15} {ic_val:>+9.4f} {icir_val:>+8.3f} {hit_val:>6.1%} "
                f"{diag.long_short_spread_annual:>+10.2%} {diag.quintile_monotonicity:>+7.2f} "
                f"{diag.mean_rank_autocorrelation:>+9.3f}"
            )

        print("\n  PAIRWISE CROSS-SECTIONAL SPEARMAN CORRELATION MATRIX")
        print(sub)
        print(cmp.correlation_matrix.round(3).to_string())
        print(f"{sep}\n")
    else:
        diag = analyze_signal(
            strategy=args.strategy,
            start_date=args.start,
            end_date=args.end,
            sample_every=args.sample_every,
            primary_horizon=args.horizon,
            n_quantiles=args.quantiles,
        )
        _print_single_report(diag)


if __name__ == "__main__":
    main()
