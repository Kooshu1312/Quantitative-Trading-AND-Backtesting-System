
"""Backtesting engine.

Runs long-only trading signals against historical prices
and computes portfolio performance metrics.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    """Container for backtest outputs."""

    # Time series
    equity_curve: pd.Series
    returns: pd.Series
    positions: pd.Series
    benchmark_equity: pd.Series

    # Scalar metrics
    total_return: float
    cagr: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    win_rate: float
    num_trades: int
    avg_trade_return: float
    benchmark_return: float

    def summary(self) -> str:
        if self.sharpe_ratio >= 2.0:
            sharpe_note = "Excellent risk-adjusted return"
        elif self.sharpe_ratio >= 1.0:
            sharpe_note = "Good risk-adjusted return"
        elif self.sharpe_ratio >= 0.5:
            sharpe_note = "Moderate risk-adjusted return"
        elif self.sharpe_ratio >= 0:
            sharpe_note = "Low risk-adjusted return"
        else:
            sharpe_note = "Negative risk-adjusted return"

        dd_pct = abs(self.max_drawdown)

        if dd_pct < 0.10:
            dd_note = "Mild"
        elif dd_pct < 0.25:
            dd_note = "Moderate"
        elif dd_pct < 0.50:
            dd_note = "Severe"
        else:
            dd_note = "Extreme"

        dd_years = self.max_drawdown_duration / 252

        if dd_years < 0.5:
            dur_note = "Recovered relatively quickly"
        elif dd_years < 1:
            dur_note = "Several months below the previous peak"
        elif dd_years < 3:
            dur_note = "Years below the previous peak"
        else:
            dur_note = f"Approximately {dd_years:.1f} years below the previous peak"

        diff = self.total_return - self.benchmark_return

        if diff > 0.01:
            bench_note = f"Strategy beat buy-and-hold by {diff:.2%}"
        elif diff < -0.01:
            bench_note = (
                f"Buy-and-hold beat the strategy by {abs(diff):.2%}"
            )
        else:
            bench_note = "Strategy and buy-and-hold had similar returns"

        lines = [
            "── Backtest Results ─────────────────────────────────────────",
            "",
            f"  Total return:        {self.total_return:>10.2%}",
            "    Overall portfolio gain or loss",
            "",
            f"  CAGR:                {self.cagr:>10.2%}",
            "    Annualized compound growth rate",
            "",
            f"  Sharpe ratio:        {self.sharpe_ratio:>10.2f}",
            f"    Risk-adjusted return — {sharpe_note}",
            "",
            f"  Sortino ratio:       {self.sortino_ratio:>10.2f}",
            "    Risk-adjusted return using downside deviation",
            "",
            f"  Max drawdown:        {self.max_drawdown:>10.2%}",
            f"    Largest peak-to-trough fall — {dd_note}",
            "",
            f"  Max DD duration:     {self.max_drawdown_duration:>10d} days",
            f"    Longest period below a previous equity peak — {dur_note}",
            "",
            f"  Completed trades:    {self.num_trades:>10d}",
            "    Number of completed entry-to-exit trades",
            "",
            f"  Win rate:            {self.win_rate:>10.2%}",
            "    Percentage of completed trades with positive returns",
            "",
            f"  Avg trade return:    {self.avg_trade_return:>10.2%}",
            "    Average net return per completed trade",
            "",
            f"  Benchmark return:    {self.benchmark_return:>10.2%}",
            "    Return from buying and holding the asset",
            f"    -> {bench_note}",
            "",
            "Note: Sharpe and Sortino assume a zero risk-free rate.",
            "Note: Trading costs include commission only.",
            "Note: Close-price data is used; execution is approximated.",
            "",
            "──────────────────────────────────────────────────────────────",
        ]

        return "\n".join(lines)


def run(
    prices: pd.Series,
    signal: pd.Series,
    initial_capital: float = 10_000.0,
    commission_pct: float = 0.001,
) -> BacktestResult:
    """Run a long-only historical backtest.

    Args:
        prices:
            Historical daily closing prices.

        signal:
            Strategy signal. Positive values mean invested;
            zero or negative values mean cash.

        initial_capital:
            Starting portfolio value.

        commission_pct:
            One-way commission as a fraction of transaction value.

    Execution assumption:
        Signals are shifted by one trading day to avoid using
        the same day's signal for that day's return. With daily
        closing prices, this is a close-to-close approximation.
        It does not simulate actual next-day opening execution.

    Returns:
        BacktestResult containing performance metrics and series.
    """

    # Validate inputs
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")

    if not isinstance(signal, pd.Series):
        raise TypeError("signal must be a pandas Series")

    if initial_capital <= 0:
        raise ValueError("initial_capital must be greater than zero")

    if not 0 <= commission_pct < 1:
        raise ValueError("commission_pct must be between 0 and 1")

    if prices.index.has_duplicates:
        raise ValueError("Price data contains duplicate dates")

    # Clean and sort price data
    prices = pd.to_numeric(prices, errors="coerce").dropna().sort_index()

    if len(prices) < 2:
        raise ValueError("At least two valid price observations are required")

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Prices contain invalid values")

    if (prices <= 0).any():
        raise ValueError("Prices must be positive")

    # Align signals with price dates
    signal = pd.to_numeric(signal, errors="coerce")
    signal = signal.reindex(prices.index).fillna(0.0)

    # Convert signals to long-only positions:
    # 1 = invested, 0 = cash
    signal = (signal > 0).astype(float)

    # Apply signals one trading day later
    positions = signal.shift(1).fillna(0.0)

    # Daily underlying asset returns
    asset_returns = prices.pct_change().fillna(0.0)

    # Transaction costs based on changes in exposure
    turnover = positions.diff().abs().fillna(0.0)
    costs = turnover * commission_pct

    # Daily strategy returns, including transaction costs
    strategy_returns = (
        (1 + positions * asset_returns) * (1 - costs) - 1
    )

    # Strategy equity curve
    equity = initial_capital * (1 + strategy_returns).cumprod()

    # Buy-and-hold benchmark
    benchmark_equity = initial_capital * (1 + asset_returns).cumprod()

    # Total return
    total_return = equity.iloc[-1] / initial_capital - 1

    # CAGR based on actual elapsed calendar time
    elapsed_days = (prices.index[-1] - prices.index[0]).days

    if elapsed_days > 0:
        years = elapsed_days / 365.25
        cagr = (equity.iloc[-1] / initial_capital) ** (1 / years) - 1
    else:
        cagr = 0.0

    # Sharpe ratio: assumes zero risk-free rate
    daily_std = strategy_returns.std()

    if daily_std > 0:
        sharpe = (
            strategy_returns.mean() / daily_std
        ) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Sortino ratio: downside deviation relative to zero return
    downside_returns = np.minimum(strategy_returns.to_numpy(), 0.0)
    downside_deviation = np.sqrt(np.mean(downside_returns ** 2))

    if downside_deviation > 0:
        sortino = (
            strategy_returns.mean() / downside_deviation
        ) * np.sqrt(252)
    else:
        sortino = 0.0

    # Drawdown from previous equity peaks
    running_max = equity.cummax()
    drawdown = (equity / running_max) - 1
    max_drawdown = drawdown.min()

    # Longest consecutive period below a previous peak
    is_drawdown = (equity < running_max).to_numpy()

    max_dd_duration = 0
    current_duration = 0

    for below_peak in is_drawdown:
        if below_peak:
            current_duration += 1
            max_dd_duration = max(max_dd_duration, current_duration)
        else:
            current_duration = 0

    # Completed trade statistics
    # A trade starts when exposure changes from 0 to 1
    # and ends when exposure changes from 1 to 0.
    completed_trade_returns = []

    trade_entry = None

    for i in range(len(positions)):
        current_position = positions.iloc[i]
        previous_position = positions.iloc[i - 1] if i > 0 else 0.0

        # Entry into a long position
        if previous_position == 0 and current_position == 1:
            trade_entry = i

        # Exit from a long position
        elif previous_position == 1 and current_position == 0:
            if trade_entry is not None:
                trade_period_returns = strategy_returns.iloc[
                    trade_entry : i + 1
                ]

                trade_return = (
                    (1 + trade_period_returns).prod() - 1
                )

                completed_trade_returns.append(trade_return)
                trade_entry = None

    # An open trade at the end is not counted as completed
    num_trades = len(completed_trade_returns)

    if num_trades > 0:
        win_rate = np.mean(
            np.array(completed_trade_returns) > 0
        )
        avg_trade_return = np.mean(completed_trade_returns)
    else:
        win_rate = 0.0
        avg_trade_return = 0.0

    # Benchmark return
    benchmark_return = benchmark_equity.iloc[-1] / initial_capital - 1

    return BacktestResult(
        equity_curve=equity,
        returns=strategy_returns,
        positions=positions,
        benchmark_equity=benchmark_equity,
        total_return=float(total_return),
        cagr=float(cagr),
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        max_drawdown=float(max_drawdown),
        max_drawdown_duration=int(max_dd_duration),
        win_rate=float(win_rate),
        num_trades=int(num_trades),
        avg_trade_return=float(avg_trade_return),
        benchmark_return=float(benchmark_return),
    )
