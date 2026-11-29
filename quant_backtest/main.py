"""Example script: single-asset strategies, multi-asset portfolio, walk-forward."""

import pandas as pd
import matplotlib.pyplot as plt
from quant_backtest.plotting import (
    compare_strategies,
    plot_results,
    plot_portfolio,
    plot_correlation,
    plot_walkforward,
    plot_sizing_comparison,
)
from quant_backtest.data import get_close_prices
from quant_backtest.strategies import STRATEGIES, sma_crossover
from quant_backtest.backtest import run
from quant_backtest.portfolio import run_portfolio
from quant_backtest.walkforward import run_walkforward
from quant_backtest.sizing import fixed_fraction, kelly, volatility_target




# ── Section 1: Single-asset strategy comparison ────────────────────────────────
def run_single_asset_demo(ticker):
    start_date = "2018-01-01"
    end_date = "2025-12-31"
    initial_capital = 10_000.0

    strategy_configs = {
        "SMA Crossover (20/50)": ("sma_crossover", {"fast_window": 20, "slow_window": 50}),
        "Momentum (20d)":        ("momentum",       {"lookback": 20}),
        "Mean Reversion (BB)":   ("mean_reversion", {"window": 20, "num_std": 2.0}),
        "RSI (14)":              ("rsi",            {"period": 14, "oversold": 30, "overbought": 70}),
    }

    print(f"\nFetching {ticker} data ({start_date} → {end_date})...")
    prices_df = get_close_prices(ticker, start=start_date, end=end_date)
    prices = prices_df[ticker]

    results = {}
    for name, (strategy_key, params) in strategy_configs.items():
        signal = STRATEGIES[strategy_key](prices, **params)
        result = run(prices, signal, initial_capital=initial_capital)
        results[name] = result
        print(f"\n{'=' * 44}\n  {name}")
        print(result.summary())

    for name, result in results.items():
        plot_results(result, title=f"{ticker} — {name}")
    compare_strategies(results)


# ── Section 2: Multi-asset portfolio ──────────────────────────────────────────
def run_portfolio_demo():
    tickers = ["SPY", "QQQ", "TLT", "GLD"]
    start_date = "2018-01-01"
    end_date = "2025-12-31"
    initial_capital = 10_000.0

    print(f"\nFetching portfolio data: {tickers} ({start_date} → {end_date})...")
    prices_df = get_close_prices(tickers, start=start_date, end=end_date)

    signals_df = pd.DataFrame(
        {ticker: sma_crossover(prices_df[ticker], fast_window=20, slow_window=50)
         for ticker in tickers}
    )

    weight_methods = {
        "Equal weight":      "equal",
        "Volatility parity": "volatility_parity",
        "Momentum weight":   "momentum",
    }

    portfolio_results = {}
    for label, method in weight_methods.items():
        result = run_portfolio(prices_df, signals_df, weight_method=method,
                               initial_capital=initial_capital)
        portfolio_results[label] = result
        print(f"\n{'=' * 44}\n  {label}")
        print(result.summary())

    for label, result in portfolio_results.items():
        plot_portfolio(result, title=f"Portfolio ({label}) — SMA Crossover")

    fig, ax = plt.subplots(figsize=(14, 5))
    for label, result in portfolio_results.items():
        ax.plot(result.equity_curve, label=label, linewidth=1.4)
    first = next(iter(portfolio_results.values()))
    ax.plot(first.benchmark_equity, label="Equal-weight B&H", linestyle="--", alpha=0.6)
    ax.set_title("Portfolio — weight method comparison (SMA Crossover signals)",
                 fontweight="bold")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    plot_correlation(prices_df, title=f"Return correlations — {', '.join(tickers)}")


# ── Section 3: Walk-forward optimization ──────────────────────────────────────
def run_walkforward_demo(ticker):
    """Demonstrate why walk-forward optimization matters.

    The core question: are the strategy parameters we picked actually good,
    or did we just find settings that happened to work in the past?

    Walk-forward answers this by:
    1. Searching for the best params on a training window.
    2. Applying them to an unseen test window.
    3. Repeating with a rolling window across the full history.

    The resulting OOS equity curve is an honest estimate of live performance.
    """
    
    start_date = "2010-01-01"   # longer history needed for enough windows
    end_date = "2025-12-31"
    initial_capital = 10_000.0

    # Grid of SMA parameters to search over.
    # 4 × 5 = 20 combinations per window.
    param_grid = {
        "fast_window": [10, 20, 30, 40],
        "slow_window": [50, 80, 100, 150, 200],
    }

    print(f"\nFetching {ticker} data ({start_date} → {end_date})...")
    prices_df = get_close_prices(ticker, start=start_date, end=end_date)
    prices = prices_df[ticker]

    print(f"\nRunning walk-forward optimization (SMA Crossover on {ticker})...")
    wf_result = run_walkforward(
        prices=prices,
        strategy_fn=sma_crossover,
        param_grid=param_grid,
        train_window=252,    # 1 year of training data
        test_window=63,      # 3 months of testing (quarterly re-optimization)
        metric="sharpe",
        initial_capital=initial_capital,
        verbose=True,
    )

    print(wf_result.summary())
    plot_walkforward(
        wf_result,
        title=f"Walk-Forward: SMA Crossover on {ticker} (252d train / 63d test, optimize Sharpe)",
    )


# ── Section 4: Position sizing ────────────────────────────────────────────────
def run_sizing_demo(ticker):
    """Show how position sizing changes the risk/return profile of a strategy.

    The same SMA crossover signal is run four ways:
      - Binary (all-in): standard all-or-nothing entry
      - Fixed fraction:  always deploy 50% of capital
      - Half Kelly:      optimal fraction derived from rolling return statistics
      - Vol target:      scale position so portfolio vol stays near 15%/year

    Key insight: sizing doesn't change *when* you trade, only *how much*.
    A well-sized strategy often has a lower total return but a much better
    Sharpe ratio and survivable drawdowns — which matters when real money
    is on the line and you need to stay in the game long enough to collect
    the edge.
    """
    
    start_date = "2010-01-01"
    end_date = "2025-12-31"
    initial_capital = 10_000.0

    print(f"\nFetching {ticker} data ({start_date} → {end_date})...")
    prices_df = get_close_prices(ticker, start=start_date, end=end_date)
    prices = prices_df[ticker]

    # Use a slower SMA crossover — more realistic, fewer whipsaws.
    signal = sma_crossover(prices, fast_window=40, slow_window=100)

    sizing_configs = {
        "Binary (all-in)":      signal,
        "Fixed fraction (50%)": fixed_fraction(signal, fraction=0.5),
        "Half Kelly":           kelly(signal, prices, window=63),
        "Vol target (15%/yr)":  volatility_target(signal, prices, target_vol=0.15),
    }

    results = {}
    for name, sized_signal in sizing_configs.items():
        result = run(prices, sized_signal, initial_capital=initial_capital)
        results[name] = result
        print(f"\n{'=' * 44}\n  {name}")
        print(result.summary())

    plot_sizing_comparison(
        results,
        title=f"{ticker} — Position sizing comparison (SMA 40/100 signal)",
    )





def main():
    ticker = input(
        "\nEnter stock ticker (e.g. AAPL, NVDA, TSLA, MSFT): "
    ).strip().upper()

    if not ticker:
        print("Please enter a stock ticker.")
        return

    print(f"\nStarting backtesting for {ticker}...")

    run_single_asset_demo(ticker)
    run_portfolio_demo()
    run_walkforward_demo(ticker)
    run_sizing_demo(ticker)

    plt.show()


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        print(f"\nERROR: {error}")
    except Exception:
        print(
            "\nSomething unexpected went wrong while running "
            "the backtest. Please check your input and try again."
        )