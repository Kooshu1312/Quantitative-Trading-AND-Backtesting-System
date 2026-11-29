"""Walk-forward optimization.

Divides a price series into rolling train/test windows. For each window:
  1. Exhaustive grid search on the training period → best parameters.
  2. Apply those parameters to the unseen test period → out-of-sample result.
  3. Concatenate all OOS results → a single honest equity curve.

The key insight: parameters chosen on training data are applied to data the
optimizer has never seen, mimicking real-world conditions.
"""

import itertools
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_backtest.backtest import BacktestResult, run


_METRIC_ATTRS: dict[str, str] = {
    "sharpe":       "sharpe_ratio",
    "sortino":      "sortino_ratio",
    "cagr":         "cagr",
    "total_return": "total_return",
}


def _metric_attr(metric: str) -> str:
    if metric not in _METRIC_ATTRS:
        raise ValueError(
            f"Unknown metric {metric!r}. Choose from: {list(_METRIC_ATTRS)}"
        )
    return _METRIC_ATTRS[metric]


@dataclass
class WalkForwardWindow:
    """Results for a single train/test window."""

    train_start: pd.Timestamp
    train_end:   pd.Timestamp
    test_start:  pd.Timestamp
    test_end:    pd.Timestamp
    best_params:       dict
    in_sample_metric:  float        # metric value on training set
    out_of_sample_result: BacktestResult


@dataclass
class WalkForwardResult:
    """Aggregated results of the full walk-forward run."""

    windows:          list[WalkForwardWindow]
    equity_curve:     pd.Series   # chained OOS equity
    returns:          pd.Series   # chained OOS daily returns
    benchmark_equity: pd.Series   # buy-and-hold over the OOS period
    naive_equity:     pd.Series   # most-common params applied without re-optimization
    naive_params:     dict        # the params used for naive_equity

    # Aggregate OOS metrics
    total_return:         float
    cagr:                 float
    sharpe_ratio:         float
    sortino_ratio:        float
    max_drawdown:         float
    max_drawdown_duration: int
    benchmark_return:     float

    # Meta
    train_window: int
    test_window:  int
    metric:       str
    param_grid:   dict

    def summary(self) -> str:
        n = len(self.windows)
        attr = _metric_attr(self.metric)

        is_vals  = [w.in_sample_metric for w in self.windows]
        oos_vals = [getattr(w.out_of_sample_result, attr) for w in self.windows]
        avg_is   = np.mean(is_vals)
        avg_oos  = np.mean(oos_vals)

        if avg_oos != 0 and not np.isnan(avg_oos):
            ratio = avg_is / avg_oos
            if ratio < 1.5:
                ratio_note = "strategy appears robust"
            elif ratio < 3.0:
                ratio_note = "moderate overfitting — results may not hold live"
            else:
                ratio_note = "severe overfitting — in-sample results are misleading"
        else:
            ratio = float("nan")
            ratio_note = "OOS performance is negative — strategy loses money live"

        # Most commonly selected params
        param_tuples = [tuple(sorted(w.best_params.items())) for w in self.windows]
        most_common_tuple, freq = Counter(param_tuples).most_common(1)[0]
        most_common_str = ", ".join(f"{k}={v}" for k, v in most_common_tuple)

        diff = self.total_return - self.benchmark_return
        if diff > 0.01:
            bench_note = f"beat buy-and-hold by {diff:.2%}"
        elif diff < -0.01:
            bench_note = f"underperformed buy-and-hold by {abs(diff):.2%}"
        else:
            bench_note = "matched buy-and-hold"

        lines = [
            "── Walk-Forward Optimization Results ────────────────────────────────",
            "",
            f"  Setup:               {n} windows  "
            f"({self.train_window}d train / {self.test_window}d test)",
            f"  Optimized for:       {self.metric}",
            "",
            "  Out-of-sample performance (the honest number):",
            f"    Total return:      {self.total_return:>10.2%}",
            f"    CAGR:              {self.cagr:>10.2%}",
            f"    Sharpe ratio:      {self.sharpe_ratio:>10.2f}",
            f"    Sortino ratio:     {self.sortino_ratio:>10.2f}",
            f"    Max drawdown:      {self.max_drawdown:>10.2%}",
            f"    Benchmark return:  {self.benchmark_return:>10.2%}",
            f"    vs. benchmark:     {bench_note}",
            "",
            "  Overfitting check:",
            f"    Avg IS  {self.metric:<12} {avg_is:>8.2f}",
            f"    Avg OOS {self.metric:<12} {avg_oos:>8.2f}",
            f"    IS/OOS ratio:      {ratio:>10.2f}  ({ratio_note})",
            "",
            f"  Most selected params ({freq}/{n} windows): {most_common_str}",
            "",
            "─────────────────────────────────────────────────────────────────────",
        ]
        return "\n".join(lines)


def run_walkforward(
    prices: pd.Series,
    strategy_fn: callable,
    param_grid: dict[str, list],
    train_window: int = 252,
    test_window: int = 63,
    metric: str = "sharpe",
    initial_capital: float = 10_000.0,
    commission_pct: float = 0.001,
    verbose: bool = True,
) -> WalkForwardResult:
    """Run walk-forward optimization.

    Args:
        prices: Daily close price series for a single asset.
        strategy_fn: Strategy function — same signature as those in strategies.py.
        param_grid: Dict mapping parameter names to lists of candidate values.
                    E.g. {"fast_window": [10, 20, 30], "slow_window": [50, 100]}.
        train_window: Number of trading days in each training period.
        test_window: Number of trading days in each test (out-of-sample) period.
        metric: Metric to maximize during grid search.
                One of: "sharpe", "sortino", "cagr", "total_return".
        initial_capital: Starting portfolio value in dollars.
        commission_pct: One-way transaction cost per trade.
        verbose: Print progress during the grid search.

    Returns:
        WalkForwardResult with a chained OOS equity curve and per-window details.
    """
    attr = _metric_attr(metric)

    keys   = list(param_grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*param_grid.values())]
    n_combos = len(combos)

    total = len(prices)
    min_days = train_window + test_window
    if total < min_days:
        raise ValueError(
            f"Need at least {min_days} days of data "
            f"(train_window={train_window} + test_window={test_window}), "
            f"got {total}."
        )

    n_windows = (total - train_window) // test_window
    if verbose:
        print(
            f"Walk-forward: {n_windows} windows × {n_combos} param combos "
            f"= {n_windows * n_combos} backtests"
        )

    windows: list[WalkForwardWindow] = []
    current_capital = initial_capital
    idx = 0

    while idx + train_window + test_window <= total:
        win_num = len(windows) + 1
        train_slice = prices.iloc[idx : idx + train_window]
        test_slice  = prices.iloc[idx + train_window : idx + train_window + test_window]

        if verbose:
            print(
                f"  Window {win_num}/{n_windows}: "
                f"train {train_slice.index[0].date()} → {train_slice.index[-1].date()}, "
                f"test  {test_slice.index[0].date()} → {test_slice.index[-1].date()}"
            )

        # Grid search on training window
        best_params: dict = {}
        best_is_metric = -np.inf
        for params in combos:
            signal = strategy_fn(train_slice, **params)
            result = run(train_slice, signal, initial_capital=1.0, commission_pct=commission_pct)
            val = getattr(result, attr)
            if val > best_is_metric:
                best_is_metric = val
                best_params = params

        # Apply best params to test window
        signal = strategy_fn(test_slice, **best_params)
        oos_result = run(
            test_slice, signal,
            initial_capital=current_capital,
            commission_pct=commission_pct,
        )
        current_capital = oos_result.equity_curve.iloc[-1]

        windows.append(WalkForwardWindow(
            train_start=train_slice.index[0],
            train_end=train_slice.index[-1],
            test_start=test_slice.index[0],
            test_end=test_slice.index[-1],
            best_params=best_params,
            in_sample_metric=best_is_metric,
            out_of_sample_result=oos_result,
        ))

        idx += test_window

    # ── Chain OOS results ────────────────────────────────────────────────────
    equity  = pd.concat([w.out_of_sample_result.equity_curve for w in windows])
    returns = pd.concat([w.out_of_sample_result.returns      for w in windows])

    # Buy-and-hold benchmark over the OOS period
    oos_prices    = prices.loc[equity.index]
    bm_returns    = oos_prices.pct_change().fillna(0.0)
    benchmark_eq  = initial_capital * (1 + bm_returns).cumprod()

    # Naive baseline: most common params across windows, no re-optimization
    param_tuples  = [tuple(sorted(w.best_params.items())) for w in windows]
    naive_params_tuple = Counter(param_tuples).most_common(1)[0][0]
    naive_params  = dict(naive_params_tuple)
    naive_signal  = strategy_fn(oos_prices, **naive_params)
    naive_result  = run(oos_prices, naive_signal,
                        initial_capital=initial_capital, commission_pct=commission_pct)
    naive_equity  = naive_result.equity_curve

    # ── Aggregate OOS metrics ────────────────────────────────────────────────
    years        = len(equity) / 252
    total_return = equity.iloc[-1] / initial_capital - 1
    cagr         = (equity.iloc[-1] / initial_capital) ** (1 / years) - 1 if years > 0 else 0.0

    sharpe   = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0.0
    downside = returns[returns < 0]
    sortino  = (
        returns.mean() / downside.std() * np.sqrt(252)
        if len(downside) > 0 and downside.std() > 0 else 0.0
    )

    running_max   = equity.cummax()
    drawdown      = (equity - running_max) / running_max
    max_drawdown  = drawdown.min()

    is_dd        = equity < running_max
    dd_groups    = (~is_dd).cumsum()
    max_dd_dur   = int(is_dd.groupby(dd_groups).sum().max()) if is_dd.any() else 0

    benchmark_return = benchmark_eq.iloc[-1] / initial_capital - 1

    return WalkForwardResult(
        windows=windows,
        equity_curve=equity,
        returns=returns,
        benchmark_equity=benchmark_eq,
        naive_equity=naive_equity,
        naive_params=naive_params,
        total_return=total_return,
        cagr=cagr,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_drawdown,
        max_drawdown_duration=max_dd_dur,
        benchmark_return=benchmark_return,
        train_window=train_window,
        test_window=test_window,
        metric=metric,
        param_grid=param_grid,
    )
