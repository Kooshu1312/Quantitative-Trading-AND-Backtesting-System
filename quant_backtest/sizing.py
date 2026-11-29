"""Position sizing methods.

Each function takes a raw signal Series (+1/0/-1) and returns a sized signal
Series (float) that can be passed directly to backtest.run().

The sign of the original signal is preserved — these functions only modulate
magnitude, not direction. The shift that prevents look-ahead bias is applied
inside backtest.run(), so sizing functions should NOT shift their outputs.

Sizing is the bridge between "I think the price will go up" (signal) and
"I will deploy X% of my capital" (position). Getting this right matters more
than most traders realize: a good strategy with bad sizing can lose money,
while a mediocre strategy with good sizing can survive.
"""

import numpy as np
import pandas as pd


def fixed_fraction(signal: pd.Series, fraction: float = 0.5) -> pd.Series:
    """Deploy a fixed fraction of capital on every trade.

    The simplest sizing rule. A fraction of 0.5 means you're 50% long when
    the signal is +1, 50% short when -1, and flat when 0.

    When to use: when you have no reliable estimate of the strategy's
    edge or the asset's volatility profile.

    Args:
        signal: Raw signal (+1/0/-1).
        fraction: Fraction of capital to deploy per trade (0 to 1).

    Returns:
        Sized signal in [-fraction, +fraction].
    """
    return signal * fraction


def kelly(
    signal: pd.Series,
    prices: pd.Series,
    window: int = 63,
    half: bool = True,
    cap: float = 1.0,
) -> pd.Series:
    """Size positions using the rolling Kelly criterion.

    The Kelly criterion maximizes the long-run geometric growth rate.
    In continuous time: f* = μ / σ²

    where μ is the expected daily return and σ² is its variance, both
    estimated from a rolling window of historical prices.

    In practice, full Kelly is mathematically optimal but psychologically
    brutal — it can imply 50%+ drawdowns. Half Kelly (the default) gives
    up some return in exchange for much smoother equity curves.

    Args:
        signal: Raw signal (+1/0/-1).
        prices: Price series aligned to signal.
        window: Days of history used to estimate μ and σ² (default: 63 = 1 quarter).
        half: If True, use f*/2 instead of f* (recommended for live trading).
        cap: Maximum position size — prevents extreme leverage in low-vol periods.

    Returns:
        Sized signal in [0, cap] × sign(signal).
    """
    asset_returns = prices.pct_change()
    mu     = asset_returns.rolling(window).mean()
    sigma2 = asset_returns.rolling(window).var()

    kelly_f = (mu / sigma2).fillna(0.0)

    if half:
        kelly_f = kelly_f / 2

    kelly_f = kelly_f.clip(0, cap)
    return signal * kelly_f


def volatility_target(
    signal: pd.Series,
    prices: pd.Series,
    target_vol: float = 0.10,
    vol_window: int = 20,
    cap: float = 1.5,
) -> pd.Series:
    """Size positions to maintain a constant target portfolio volatility.

    Scales exposure inversely with realized volatility so that each period
    contributes roughly the same dollar risk to the portfolio:

        size = target_vol / realized_vol   (capped at `cap`)

    When the asset is quiet (low realized vol), deploy more capital.
    When the asset is turbulent (high realized vol), pull back.

    This is the core idea behind many institutional "risk parity" strategies
    (e.g., AQR). It doesn't improve average returns, but it dramatically
    smooths the equity curve and reduces tail losses.

    Args:
        signal: Raw signal (+1/0/-1).
        prices: Price series aligned to signal.
        target_vol: Target annualized portfolio volatility (e.g., 0.10 = 10%/year).
        vol_window: Days used to estimate realized volatility (default: 20 = 1 month).
        cap: Maximum position size — limits leverage when volatility is very low.

    Returns:
        Sized signal in [-cap, +cap].
    """
    daily_returns = prices.pct_change()
    realized_vol  = daily_returns.rolling(vol_window).std() * np.sqrt(252)

    size = (target_vol / realized_vol).clip(0, cap).fillna(0.0)
    return signal * size
