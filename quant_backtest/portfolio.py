
"""Multi-asset portfolio backtesting.

Supports long-only portfolios with equal, inverse-volatility,
and momentum-based allocation.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PortfolioBacktestResult:
    """Container for portfolio backtest outputs."""

    equity_curve: pd.Series
    returns: pd.Series
    weights: pd.DataFrame
    asset_returns: pd.DataFrame
    benchmark_equity: pd.Series

    total_return: float
    cagr: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    num_rebalances: int
    benchmark_return: float

    def summary(self) -> str:
        tickers = list(self.weights.columns)
        avg_weights = self.weights.mean()
        average_cash = max(0.0, 1.0 - avg_weights.sum())

        diff = self.total_return - self.benchmark_return

        if diff > 0.01:
            bench_note = (
                f"Strategy beat buy-and-hold by {diff:.2%}"
            )
        elif diff < -0.01:
            bench_note = (
                f"Buy-and-hold beat strategy by {abs(diff):.2%}"
            )
        else:
            bench_note = "Strategy and benchmark had similar returns"

        lines = [
            "── Portfolio Backtest Results ─────────────────────────────────",
            "",
            f"  Assets:              {', '.join(tickers)}",
            "",
            f"  Total return:        {self.total_return:>10.2%}",
            "    Cumulative portfolio gain or loss",
            "",
            f"  CAGR:                {self.cagr:>10.2%}",
            "    Annualized compound growth rate",
            "",
            f"  Sharpe ratio:        {self.sharpe_ratio:>10.2f}",
            "    Annualized risk-adjusted return",
            "",
            f"  Sortino ratio:       {self.sortino_ratio:>10.2f}",
            "    Annualized return relative to downside deviation",
            "",
            f"  Max drawdown:        {self.max_drawdown:>10.2%}",
            "    Largest peak-to-trough portfolio decline",
            "",
            f"  Max DD duration:     {self.max_drawdown_duration:>10d} days",
            "    Longest period below a previous equity peak",
            "",
            f"  Rebalances:          {self.num_rebalances:>10d}",
            "    Trading days with a change in portfolio weights",
            "",
            f"  Benchmark return:    {self.benchmark_return:>10.2%}",
            "    Equal initial allocation, then buy-and-hold",
            f"    -> {bench_note}",
            "",
            "  Average allocation:",
        ]

        for ticker in tickers:
            lines.append(
                f"    {ticker:<15} {avg_weights[ticker]:>7.2%}"
            )

        lines.append(f"    {'Cash':<15} {average_cash:>7.2%}")
        lines.extend([
            "",
            "  Assumptions:",
            "    - Zero return on uninvested cash",
            "    - Zero risk-free rate for Sharpe and Sortino",
            "    - Commission only; excludes taxes and slippage",
            "    - Close-price execution approximation",
            "",
            "──────────────────────────────────────────────────────────────",
        ])

        return "\n".join(lines)


def _compute_weights(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    method: str,
    vol_window: int,
) -> pd.DataFrame:
    """Calculate long-only portfolio weights.

    Signals are shifted one trading day to avoid look-ahead bias.
    Negative and zero signals are treated as cash.

    All active weights sum to 1. If no asset is active,
    the portfolio remains in cash.
    """

    positions = (
        signals.reindex(index=prices.index, columns=prices.columns)
        .fillna(0.0)
        .shift(1)
        .fillna(0.0)
    )

    active = (positions > 0).astype(float)

    if method == "equal":
        active_count = active.sum(axis=1).replace(0, np.nan)
        weights = active.div(active_count, axis=0).fillna(0.0)

    elif method == "volatility_parity":
        # Inverse-volatility weighting, not full risk parity.
        asset_returns = prices.pct_change()

        volatility = (
            asset_returns
            .rolling(vol_window)
            .std()
            .shift(1)
        )

        inverse_volatility = (
            1.0 / volatility
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        inverse_volatility = inverse_volatility * active

        row_total = inverse_volatility.sum(axis=1).replace(0, np.nan)

        weights = (
            inverse_volatility
            .div(row_total, axis=0)
            .fillna(0.0)
        )

    elif method == "momentum":
        # Positive historical momentum determines relative allocation.
        momentum = prices.pct_change(vol_window).shift(1)

        positive_momentum = momentum.clip(lower=0.0)
        positive_momentum = positive_momentum * active

        row_total = positive_momentum.sum(axis=1).replace(0, np.nan)

        weights = (
            positive_momentum
            .div(row_total, axis=0)
            .fillna(0.0)
        )

    else:
        raise ValueError(
            f"Unknown weight_method {method!r}. "
            "Choose 'equal', 'volatility_parity', or 'momentum'."
        )

    return weights


def run_portfolio(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    weight_method: str = "equal",
    initial_capital: float = 10_000.0,
    commission_pct: float = 0.001,
    vol_window: int = 20,
) -> PortfolioBacktestResult:
    """Run a long-only multi-asset portfolio backtest.

    Args:
        prices:
            Historical daily closing prices, one column per asset.

        signals:
            Strategy signals aligned to the price dates.
            Positive = long; zero or negative = cash.

        weight_method:
            'equal', 'volatility_parity', or 'momentum'.

        initial_capital:
            Starting portfolio value.

        commission_pct:
            One-way commission as a fraction of portfolio turnover.

        vol_window:
            Historical lookback window for volatility and momentum.

    Returns:
        PortfolioBacktestResult containing portfolio metrics and series.
    """

    # Validate inputs
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame")

    if not isinstance(signals, pd.DataFrame):
        raise TypeError("signals must be a pandas DataFrame")

    if initial_capital <= 0:
        raise ValueError("initial_capital must be greater than zero")

    if not 0 <= commission_pct < 1:
        raise ValueError("commission_pct must be between 0 and 1")

    if vol_window <= 0:
        raise ValueError("vol_window must be positive")

    if prices.empty or prices.shape[1] == 0:
        raise ValueError("prices cannot be empty")

    if prices.index.has_duplicates:
        raise ValueError("Price data contains duplicate dates")

    if prices.columns.has_duplicates:
        raise ValueError("Price data contains duplicate asset columns")

    # Sort and validate historical prices
    prices = prices.copy().sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce")

    if prices.isna().any().any():
        raise ValueError(
            "Price data contains missing values. "
            "Align or clean all asset prices before backtesting."
        )

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Price data contains invalid values")

    if (prices <= 0).any().any():
        raise ValueError("All asset prices must be positive")

    if len(prices) < 2:
        raise ValueError("At least two price observations are required")

    # Align signals with prices
    signals = signals.reindex(
        index=prices.index,
        columns=prices.columns,
    ).fillna(0.0)

    signals = signals.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Historical daily asset returns
    asset_returns = prices.pct_change().fillna(0.0)

    # Calculate portfolio weights
    weights = _compute_weights(
        prices=prices,
        signals=signals,
        method=weight_method,
        vol_window=vol_window,
    )

    # Daily portfolio turnover includes both purchases and sales.
    turnover = (
        weights.diff()
        .abs()
        .sum(axis=1)
        .fillna(0.0)
    )

    costs = turnover * commission_pct

    # Portfolio return before transaction costs
    gross_returns = (weights * asset_returns).sum(axis=1)

    # Apply transaction costs multiplicatively
    portfolio_returns = (
        (1.0 + gross_returns) * (1.0 - costs) - 1.0
    )

    # Portfolio equity curve
    equity = initial_capital * (1.0 + portfolio_returns).cumprod()

    # Benchmark:
    # Invest equal amounts in every asset initially and hold them.
    normalized_prices = prices.div(prices.iloc[0], axis=1)

    benchmark_equity = (
        normalized_prices.mean(axis=1) * initial_capital
    )

    # Total portfolio return
    total_return = equity.iloc[-1] / initial_capital - 1.0

    # CAGR based on actual elapsed calendar time
    elapsed_days = (prices.index[-1] - prices.index[0]).days

    if elapsed_days > 0:
        years = elapsed_days / 365.25
        cagr = (
            equity.iloc[-1] / initial_capital
        ) ** (1.0 / years) - 1.0
    else:
        cagr = 0.0

    # Sharpe ratio: assumes zero risk-free rate
    daily_std = portfolio_returns.std()

    if daily_std > 0:
        sharpe = (
            portfolio_returns.mean() / daily_std
        ) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Sortino ratio: downside deviation relative to zero
    downside_returns = np.minimum(
        portfolio_returns.to_numpy(),
        0.0,
    )

    downside_deviation = np.sqrt(
        np.mean(downside_returns ** 2)
    )

    if downside_deviation > 0:
        sortino = (
            portfolio_returns.mean() / downside_deviation
        ) * np.sqrt(252)
    else:
        sortino = 0.0

    # Maximum drawdown
    running_max = equity.cummax()
    drawdown = (equity / running_max) - 1.0
    max_drawdown = drawdown.min()

    # Maximum consecutive days below a previous peak
    is_drawdown = (equity < running_max).to_numpy()

    max_dd_duration = 0
    current_duration = 0

    for below_peak in is_drawdown:
        if below_peak:
            current_duration += 1
            max_dd_duration = max(
                max_dd_duration,
                current_duration,
            )
        else:
            current_duration = 0

    # Count actual changes in portfolio weights
    daily_weight_changes = (
        weights.diff()
        .abs()
        .sum(axis=1)
        .fillna(0.0)
    )

    num_rebalances = int(
        (daily_weight_changes > 1e-8).sum()
    )

    # Benchmark return
    benchmark_return = (
        benchmark_equity.iloc[-1] / initial_capital
    ) - 1.0

    return PortfolioBacktestResult(
        equity_curve=equity,
        returns=portfolio_returns,
        weights=weights,
        asset_returns=asset_returns,
        benchmark_equity=benchmark_equity,
        total_return=float(total_return),
        cagr=float(cagr),
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        max_drawdown=float(max_drawdown),
        max_drawdown_duration=int(max_dd_duration),
        num_rebalances=num_rebalances,
        benchmark_return=float(benchmark_return),
    )
