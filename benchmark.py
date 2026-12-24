"""Computes NIFTY 50 benchmark metrics using the same 252-day convention as Nifty-Quant."""

import argparse
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from nifty_quant.domain.metrics import calculate_metrics

NIFTY_TICKER = "^NSEI"
TRADING_DAYS = 252


def fetch_index(start: str, end: str | None, ticker: str = NIFTY_TICKER) -> pd.Series:
    yf_end = (date.fromisoformat(end) + timedelta(days=1)).isoformat() if end else None
    raw = yf.download(
        ticker,
        start=start,
        end=yf_end,
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker}. Check your internet connection.")

    close = raw["Close"].squeeze()
    close.name = ticker
    return close.dropna()


def compute_metrics(
    prices: pd.Series,
    initial_capital: float,
    risk_free_rate: float = 0.065,
) -> dict:
    """Compute benchmark metrics aligned with Nifty-Quant's 252-day trading convention."""
    returns = prices.pct_change().dropna()
    equity_curve = (1 + returns).cumprod() * initial_capital
    perf_metrics = calculate_metrics(
        returns=returns,
        equity_curve=equity_curve,
        risk_free_rate=risk_free_rate,
        annualization_factor=TRADING_DAYS,
        initial_capital=initial_capital,
    )
    years = len(returns) / float(TRADING_DAYS)

    return {
        "ticker": str(prices.name or NIFTY_TICKER),
        "start_date": prices.index[0].date(),
        "end_date": prices.index[-1].date(),
        "years": round(years, 2),
        "start_value": round(float(prices.iloc[0]), 2),
        "end_value": round(float(prices.iloc[-1]), 2),
        "start_equity": round(initial_capital, 2),
        "end_equity": round(float(equity_curve.iloc[-1]), 2),
        "total_return": perf_metrics.total_return,
        "cagr": perf_metrics.annual_return,
        "annual_vol": perf_metrics.volatility_annual,
        "max_drawdown": perf_metrics.max_drawdown,
        "sharpe": perf_metrics.sharpe_ratio,
        "sortino": perf_metrics.sortino_ratio,
        "calmar": perf_metrics.calmar_ratio,
        "downside_volatility": perf_metrics.downside_volatility_annual,
        "risk_free_rate": risk_free_rate,
        "observations": len(returns),
        "equity_curve": equity_curve,
        "returns": returns,
    }


def print_report(m: dict, strategy_return: float | None = None) -> None:
    SEP = "─" * 54

    print(f"\n{'NIFTY 50 BENCHMARK REPORT':^54}")
    print(SEP)
    print(f"  Ticker          {m['ticker']}")
    if m["ticker"] == "^NSEI":
        print("  Note            Price Return Index (ex-dividends; use NIFTYBEES.NS for TRI proxy)")
    print(f"  Period          {m['start_date']}  →  {m['end_date']}")
    print(f"  Duration        {m['years']:.2f} trading yrs  ({m['observations']:,} trading days)")
    print(SEP)
    print(f"  Index start     {m['start_value']:>12,.2f}")
    print(f"  Index end       {m['end_value']:>12,.2f}")
    print(SEP)
    print(f"  Start equity    ₹{m['start_equity']:>12,.2f}")
    print(f"  End equity      ₹{m['end_equity']:>12,.2f}")
    print(SEP)
    print(f"  Total return    {m['total_return']:>+11.2%}")
    print(f"  Annual return   {m['cagr']:>+11.2%}  p.a. (252d)")
    print(f"  Annual vol      {m['annual_vol']:>11.2%}  p.a.")
    print(f"  Max drawdown    {m['max_drawdown']:>11.2%}")
    print(SEP)
    print(f"  Sharpe ratio    {m['sharpe']:>11.4f}  (Rf = {m['risk_free_rate']:.2%})")
    print(f"  Sortino ratio   {m['sortino']:>11.4f}")
    if m["calmar"] is not None:
        print(f"  Calmar ratio    {m['calmar']:>11.4f}")
    print(f"  Downside vol    {m['downside_volatility']:>11.2%}  p.a.")

    if strategy_return is not None:
        alpha = strategy_return - m["total_return"]
        print(SEP)
        print(f"  Strategy return {strategy_return:>+11.2%}")
        print(f"  Benchmark       {m['total_return']:>+11.2%}")
        print(f"  Excess return   {alpha:>+11.2%}  total")

    print(SEP)

    annual = (
        m["returns"]
        .groupby(m["returns"].index.year)
        .apply(lambda r: (1 + r).prod() - 1)
    )
    print("\n  Annual returns:")
    for yr, ret in annual.items():
        bar = "█" * int(abs(ret) * 40)
        sign = "+" if ret >= 0 else "-"
        print(f"  {yr}  {sign}{abs(ret):5.1%}  {bar}")
    print()


def parse_args():
    parser = argparse.ArgumentParser(description="NIFTY 50 benchmark calculator")
    parser.add_argument("--ticker",   default=NIFTY_TICKER, help="Benchmark ticker (e.g. ^NSEI or NIFTYBEES.NS)")
    parser.add_argument("--start",    default="2022-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end",      default=None,         help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--capital",  default=1_000_000,    type=float, help="Initial capital in INR")
    parser.add_argument("--rf",       default=0.065,        type=float, help="Annualized risk-free rate (default: 0.065)")
    parser.add_argument("--strategy", default=None,         type=float,
                        help="Strategy total return as decimal e.g. 0.7967 for 79.67%%")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print(f"Fetching {args.ticker} data from {args.start} to {args.end or 'today'}...")
    prices = fetch_index(start=args.start, end=args.end, ticker=args.ticker)

    metrics = compute_metrics(prices, initial_capital=args.capital, risk_free_rate=args.rf)
    print_report(metrics, strategy_return=args.strategy)