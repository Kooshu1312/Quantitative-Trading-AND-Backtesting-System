
"""Data fetching utilities using Yahoo Finance."""

import pandas as pd
import yfinance as yf


def fetch_ohlcv(
    tickers: str | list[str],
    start: str = "2015-01-01",
    end: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance."""

    try:
        data = yf.download(
            tickers,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
    except Exception as error:
        raise ValueError(
            f"Could not fetch stock data for '{tickers}'. "
            "Please check your ticker symbol and internet connection."
        ) from error

    if data is None or data.empty:
        raise ValueError(
            f"No stock data found for '{tickers}'. "
            "Please check the ticker symbol and try again. "
            "For Indian NSE stocks, use the .NS suffix "
            "(example: RELIANCE.NS)."
        )

    return data


def get_close_prices(
    tickers: str | list[str],
    start: str = "2015-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Return only Close prices."""

    data = fetch_ohlcv(tickers, start=start, end=end)

    if isinstance(tickers, str):
        tickers = [tickers]

    if isinstance(data.columns, pd.MultiIndex):
        try:
            close = data["Close"]
        except KeyError:
            raise ValueError(
                f"Closing price data is unavailable for '{tickers}'."
            ) from None

        if isinstance(close, pd.Series):
            return close.to_frame(name=tickers[0])

        return close

    if len(tickers) == 1:
        if "Close" not in data.columns:
            raise ValueError(
                f"Closing price data is unavailable for '{tickers[0]}'."
            )

        return data[["Close"]].rename(columns={"Close": tickers[0]})

    if "Close" not in data.columns:
        raise ValueError("Closing price data is unavailable.")

    return data["Close"]
