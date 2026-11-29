"""Feature engineering for ML-based signals.

Each feature describes the state of the market on a given day using only
information available at the close of that day (no look-ahead bias).

Features are the inputs to the ML model. The model learns which combination
of features best predicts the direction of the price over the next N days.
"""

import numpy as np
import pandas as pd


def _rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta    = prices.diff()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs       = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def build_features(
    prices: pd.Series,
    volume: pd.Series | None = None,
) -> pd.DataFrame:
    """Build feature matrix from price (and optionally volume) data.

    Args:
        prices: Daily close prices for a single asset.
        volume: Daily trading volume. If None, volume features are skipped.

    Returns:
        DataFrame with one row per day and one column per feature.
        Rows with insufficient history will contain NaN and should be dropped
        before training.
    """
    df = pd.DataFrame(index=prices.index)

    # Past returns over different horizons
    for n in [1, 5, 10, 20]:
        df[f"return_{n}d"] = prices.pct_change(n)

    # Annualized realized volatility over different windows
    daily_returns = prices.pct_change()
    for n in [10, 20]:
        df[f"vol_{n}d"] = daily_returns.rolling(n).std() * np.sqrt(252)

    # RSI: momentum oscillator (0–100)
    df["rsi_14"] = _rsi(prices, period=14)

    # Bollinger Band position: how far the price is from its 20-day mean,
    # normalized by the band width. 0 = at the mean, +1 = at upper band, -1 = at lower band.
    sma20 = prices.rolling(20).mean()
    std20 = prices.rolling(20).std()
    df["bb_position"] = (prices - sma20) / (2 * std20 + 1e-8)

    # Volume relative to its 20-day average (anomaly detector)
    if volume is not None:
        df["volume_relative"] = volume / volume.rolling(20).mean()

    return df


def build_label(prices: pd.Series, horizon: int = 5) -> pd.Series:
    """Build binary directional label for supervised learning.

    Label at day t: did the price rise over the next `horizon` days?
      +1 → price went up
      -1 → price went down or stayed flat

    Args:
        prices: Daily close prices.
        horizon: Number of days to look forward.

    Returns:
        Series of +1/-1 labels. The last `horizon` rows will be NaN because
        the future return is not yet known.
    """
    future_return = prices.pct_change(horizon).shift(-horizon)
    label = pd.Series(np.where(future_return > 0, 1, -1), index=prices.index,
                      dtype=float)
    label.iloc[-horizon:] = np.nan
    return label
