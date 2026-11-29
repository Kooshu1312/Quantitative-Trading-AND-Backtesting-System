from datetime import date
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from quant_backtest.data import get_close_prices
from quant_backtest.strategies import STRATEGIES
from quant_backtest.backtest import run
from quant_backtest.portfolio import run_portfolio

app = FastAPI(title="Backtest Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STRATEGY_INFO = {
    "sma_crossover": {
        "name": "Moving Average Crossover",
        "description": "Compares a faster and slower average price. It enters when the faster average moves above the slower one.",
        "params": {"fast_window": 20, "slow_window": 50},
    },
    "momentum": {
        "name": "Momentum",
        "description": "Checks how much the stock price changed over a chosen number of trading days.",
        "params": {"lookback": 20, "threshold": 0.0},
    },
    "mean_reversion": {
        "name": "Price Band Strategy",
        "description": "Looks for prices that move unusually far away from their recent average.",
        "params": {"window": 20, "num_std": 2.0},
    },
    "rsi": {
        "name": "RSI",
        "description": "Uses recent upward and downward price moves to identify unusually strong or weak periods.",
        "params": {"period": 14, "oversold": 30.0, "overbought": 70.0},
    },
}

class BacktestRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=30)
    strategy: str
    start_date: date
    end_date: date
    initial_capital: float = Field(default=100000, gt=0)
    commission_pct: float = Field(default=0.001, ge=0, le=0.1)


class PortfolioRequest(BaseModel):
    tickers: list[str] = Field(min_length=2, max_length=10)
    strategy: str
    weight_method: str = "equal"
    start_date: date
    end_date: date
    initial_capital: float = Field(default=100000, gt=0)
    commission_pct: float = Field(default=0.001, ge=0, le=0.1)

@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.get("/api/strategies")
def strategies():
    return STRATEGY_INFO

@app.post("/api/backtest")
def run_backtest(request: BacktestRequest) -> dict[str, Any]:
    ticker = request.ticker.strip().upper()
    if request.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail="Please choose one of the available strategies.")
    if request.start_date >= request.end_date:
        raise HTTPException(status_code=400, detail="The start date must be earlier than the end date.")

    # Yahoo Finance treats the end date as exclusive; add one day to include the date selected.
    end_exclusive = (pd.Timestamp(request.end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        prices_df = get_close_prices(
            ticker,
            start=request.start_date.strftime("%Y-%m-%d"),
            end=end_exclusive,
        )
        if ticker not in prices_df.columns:
            raise ValueError(f"No closing-price column was returned for {ticker}.")
        prices = prices_df[ticker].dropna()
        if len(prices) < 60:
            raise ValueError("There is not enough historical data for this test. Choose a longer date range.")
        strategy_fn = STRATEGIES[request.strategy]
        signal = strategy_fn(prices, **STRATEGY_INFO[request.strategy]["params"])
        result = run(
            prices,
            signal,
            initial_capital=request.initial_capital,
            commission_pct=request.commission_pct,
        )
    except Exception as exc:
        message = str(exc)
        if "No stock data found" in message or "No data returned" in message:
            message = f"We couldn't find historical data for {ticker}. Check the ticker. For Indian NSE shares, try adding .NS (for example, RELIANCE.NS)."
        elif "Could not fetch stock data" in message:
            message = f"We couldn't download data for {ticker}. Check your internet connection and ticker symbol."
        raise HTTPException(status_code=422, detail=message) from None

    dates = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in result.equity_curve.index]
    equity = [round(float(x), 2) for x in result.equity_curve.values]
    benchmark = [round(float(x), 2) for x in result.benchmark_equity.values]
    drawdown = ((result.equity_curve / result.equity_curve.cummax()) - 1).fillna(0)

    return {
        "ticker": ticker,
        "strategy": STRATEGY_INFO[request.strategy]["name"],
        "start_date": dates[0],
        "end_date": dates[-1],
        "metrics": {
            "initial_capital": request.initial_capital,
            "final_value": round(float(result.equity_curve.iloc[-1]), 2),
            "total_return": float(result.total_return),
            "cagr": float(result.cagr),
            "sharpe_ratio": float(result.sharpe_ratio),
            "max_drawdown": float(result.max_drawdown),
            "win_rate": float(result.win_rate),
            "num_trades": int(result.num_trades),
            "benchmark_return": float(result.benchmark_return),
        },
        "chart": {
            "dates": dates,
            "strategy": equity,
            "buy_and_hold": benchmark,
            "drawdown": [round(float(x), 5) for x in drawdown.values],
        },
        "notice": "This is a historical simulation, not a forecast or investment recommendation.",
    }

@app.post("/api/portfolio-backtest")
def run_portfolio_backtest(request: PortfolioRequest) -> dict[str, Any]:
    tickers = list(dict.fromkeys(t.strip().upper() for t in request.tickers if t.strip()))

    if len(tickers) < 2:
        raise HTTPException(status_code=400, detail="Choose at least two different Indian stocks.")
    if len(tickers) > 10:
        raise HTTPException(status_code=400, detail="For this version, choose no more than 10 stocks.")
    if request.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail="Please choose one of the available strategies.")
    if request.weight_method not in {"equal", "volatility_parity", "momentum"}:
        raise HTTPException(status_code=400, detail="Choose a valid portfolio allocation method.")
    if request.start_date >= request.end_date:
        raise HTTPException(status_code=400, detail="The start date must be earlier than the end date.")

    end_exclusive = (pd.Timestamp(request.end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        prices = get_close_prices(
            tickers,
            start=request.start_date.strftime("%Y-%m-%d"),
            end=end_exclusive,
        )
        prices = prices.dropna(axis=1, how="all")
        available = [ticker for ticker in tickers if ticker in prices.columns]
        missing = [ticker for ticker in tickers if ticker not in available]
        if missing:
            raise ValueError(f"No historical price data was returned for: {', '.join(missing)}.")
        prices = prices[available].dropna()
        if len(prices) < 60:
            raise ValueError("There is not enough overlapping historical data. Choose a longer date range.")

        strategy_fn = STRATEGIES[request.strategy]
        signals = pd.DataFrame({
            ticker: strategy_fn(prices[ticker], **STRATEGY_INFO[request.strategy]["params"])
            for ticker in available
        }, index=prices.index)

        result = run_portfolio(
            prices,
            signals,
            weight_method=request.weight_method,
            initial_capital=request.initial_capital,
            commission_pct=request.commission_pct,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    dates = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in result.equity_curve.index]
    return {
        "tickers": available,
        "strategy": STRATEGY_INFO[request.strategy]["name"],
        "weight_method": request.weight_method,
        "start_date": dates[0],
        "end_date": dates[-1],
        "metrics": {
            "initial_capital": request.initial_capital,
            "final_value": round(float(result.equity_curve.iloc[-1]), 2),
            "total_return": float(result.total_return),
            "cagr": float(result.cagr),
            "sharpe_ratio": float(result.sharpe_ratio),
            "sortino_ratio": float(result.sortino_ratio),
            "max_drawdown": float(result.max_drawdown),
            "max_drawdown_duration": int(result.max_drawdown_duration),
            "num_rebalances": int(result.num_rebalances),
            "benchmark_return": float(result.benchmark_return),
        },
        "chart": {
            "dates": dates,
            "portfolio": [round(float(x), 2) for x in result.equity_curve.values],
            "benchmark": [round(float(x), 2) for x in result.benchmark_equity.values],
        },
        "average_allocation": {
            ticker: round(float(result.weights[ticker].mean()), 4)
            for ticker in available
        },
        "notice": "This is a historical portfolio simulation, not a forecast or investment recommendation.",
    }

