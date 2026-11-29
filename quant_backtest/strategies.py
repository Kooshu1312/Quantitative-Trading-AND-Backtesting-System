
"""Trading strategies.

Each strategy takes historical prices and returns a long-only signal.

Signals:
    1 = Invested (long)
    0 = Cash (flat)

All strategies are designed for historical, long-only backtesting.
"""

import numpy as np
import pandas as pd


def validate_prices(prices: pd.Series) -> None:
    """Validate price input."""
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")

    if prices.empty:
        raise ValueError("prices cannot be empty")

    if not prices.index.is_unique:
        raise ValueError("prices cannot contain duplicate dates")

    if not np.isfinite(prices.dropna().to_numpy()).all():
        raise ValueError("prices contain invalid values")

    if (prices.dropna() <= 0).any():
        raise ValueError("prices must be positive")


# ---------------------------------------------------------------------------
# Strategy 1: SMA Crossover
# ---------------------------------------------------------------------------
def sma_crossover(
    prices: pd.Series,
    fast_window: int = 20,
    slow_window: int = 50,
) -> pd.Series:
    """Go long when fast SMA is above slow SMA; otherwise stay in cash."""

    validate_prices(prices)

    if fast_window <= 0 or slow_window <= 0:
        raise ValueError("SMA windows must be positive")

    if fast_window >= slow_window:
        raise ValueError("fast_window must be smaller than slow_window")

    fast = prices.rolling(fast_window).mean()
    slow = prices.rolling(slow_window).mean()

    signal = pd.Series(0.0, index=prices.index)

    signal[fast > slow] = 1.0

    # Stay in cash until both moving averages are available
    signal[slow.isna()] = 0.0

    return signal


# ---------------------------------------------------------------------------
# Strategy 2: Momentum
# ---------------------------------------------------------------------------
def momentum(
    prices: pd.Series,
    lookback: int = 20,
    threshold: float = 0.0,
) -> pd.Series:
    """Go long when lookback-period return exceeds the threshold."""

    validate_prices(prices)

    if lookback <= 0:
        raise ValueError("lookback must be positive")

    if threshold < 0:
        raise ValueError("threshold cannot be negative")

    roc = prices.pct_change(lookback)

    signal = pd.Series(0.0, index=prices.index)
    signal[roc > threshold] = 1.0

    return signal


# ---------------------------------------------------------------------------
# Strategy 3: Mean Reversion (Bollinger Bands)
# ---------------------------------------------------------------------------
def mean_reversion(
    prices: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.Series:
    """Go long when price falls below the lower Bollinger Band."""

    validate_prices(prices)

    if window <= 0:
        raise ValueError("window must be positive")

    if num_std <= 0:
        raise ValueError("num_std must be positive")

    sma = prices.rolling(window).mean()
    std = prices.rolling(window).std()

    lower_band = sma - num_std * std

    signal = pd.Series(0.0, index=prices.index)
    signal[prices < lower_band] = 1.0

    return signal


# ---------------------------------------------------------------------------
# Strategy 4: RSI
# ---------------------------------------------------------------------------
def rsi_strategy(
    prices: pd.Series,
    period: int = 14,
    oversold: float = 30.0,
    overbought: float = 70.0,
) -> pd.Series:
    """Go long when RSI is below the oversold threshold."""

    validate_prices(prices)

    if period <= 0:
        raise ValueError("period must be positive")

    if not 0 < oversold < overbought < 100:
        raise ValueError(
            "Thresholds must satisfy 0 < oversold < overbought < 100"
        )

    delta = prices.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False,
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # If average loss is zero but average gain is positive,
    # RSI is 100. If both are zero, RSI is undefined.
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)

    signal = pd.Series(0.0, index=prices.index)
    signal[rsi < oversold] = 1.0

    return signal


# ---------------------------------------------------------------------------
# Strategy Registry
# ---------------------------------------------------------------------------
STRATEGIES: dict[str, callable] = {
    "sma_crossover": sma_crossover,
    "momentum": momentum,
    "mean_reversion": mean_reversion,
    "rsi": rsi_strategy,
}
