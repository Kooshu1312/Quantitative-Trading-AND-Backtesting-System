# Backtest Studio — local dashboard

This adds a beginner-friendly React website to the existing `quant_backtest` Python package. The original backtesting engine is used for the calculations.

## 1. Install Python dependencies

Open a terminal in the project root (the folder containing `quant_backtest`):

```powershell
python -m pip install -r requirements-dashboard.txt
```

## 2. Start the Python API

In terminal 1, from the project root:

```powershell
python -m uvicorn backend.main:app --reload
```

The API runs at `http://127.0.0.1:8000`. You can check `http://127.0.0.1:8000/docs` for its test page.

## 3. Start the website

Open terminal 2:

```powershell
cd frontend
npm install
npm run dev
```

Open the local address Vite prints (normally `http://localhost:5173`).

## 4. Try it

For Indian NSE listings, enter a Yahoo Finance ticker such as `RELIANCE.NS`, `TCS.NS`, or `M&M.NS`. For US listings, try `AAPL` or `NVDA`.

Choose a strategy, dates, and starting amount, then press **Run backtest**. The app displays historical results from the existing Python engine.

## Notes

- This is a local development setup, not a deployed public website.
- The dashboard currently supports the four single-stock strategies from `quant_backtest.strategies`.
- The separate multi-asset portfolio, walk-forward and position-sizing modules remain in the Python project; they are not yet exposed as dashboard pages.
- This is educational historical analysis, not financial advice or a prediction of future prices.
- The original uploaded ZIP did not include a `pyproject.toml`, README, or tests folder. This dashboard package keeps the source files that were present and adds the website/API files.
