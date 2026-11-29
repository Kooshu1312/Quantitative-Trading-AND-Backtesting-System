"""Visualization utilities for backtest results."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

from quant_backtest.backtest import BacktestResult
from quant_backtest.portfolio import PortfolioBacktestResult


def plot_results(result: BacktestResult, title: str = "Backtest") -> plt.Figure:
    """Plot equity curve, drawdown, and positions.

    Returns the matplotlib Figure so callers can save or show it.
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # --- Equity curve ---
    ax = axes[0]
    ax.plot(result.equity_curve, label="Strategy", linewidth=1.2)
    ax.plot(result.benchmark_equity, label="Buy & Hold", linewidth=1.0, alpha=0.7)
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    # --- Drawdown ---
    ax = axes[1]
    running_max = result.equity_curve.cummax()
    drawdown = (result.equity_curve - running_max) / running_max
    ax.fill_between(drawdown.index, drawdown, 0, color="red", alpha=0.3)
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)

    # --- Positions ---
    ax = axes[2]
    ax.fill_between(
        result.positions.index,
        result.positions,
        0,
        step="post",
        alpha=0.4,
        color="steelblue",
    )
    ax.set_ylabel("Position")
    ax.set_xlabel("Date")
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["Short", "Flat", "Long"])
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def compare_strategies(
    results: dict[str, BacktestResult],
) -> plt.Figure:
    """Overlay equity curves from multiple strategies on one chart."""
    fig, ax = plt.subplots(figsize=(12, 5))

    for name, res in results.items():
        ax.plot(res.equity_curve, label=name, linewidth=1.2)

    # Add benchmark from first result
    first = next(iter(results.values()))
    ax.plot(first.benchmark_equity, label="Buy & Hold", linestyle="--", alpha=0.6)

    ax.set_ylabel("Portfolio Value ($)")
    ax.set_xlabel("Date")
    ax.set_title("Strategy Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_portfolio(
    result: PortfolioBacktestResult,
    title: str = "Portfolio",
) -> plt.Figure:
    """3-panel portfolio chart: equity curve, drawdown, and weight allocation over time."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Panel 1: Equity curve vs benchmark
    ax = axes[0]
    ax.plot(result.equity_curve.index, result.equity_curve.values,
            label="Strategy", linewidth=1.5)
    ax.plot(result.benchmark_equity.index, result.benchmark_equity.values,
            label="Equal-weight B&H", linewidth=1.2, linestyle="--", alpha=0.7)
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    # Panel 2: Drawdown
    ax = axes[1]
    running_max = result.equity_curve.cummax()
    drawdown = (result.equity_curve - running_max) / running_max
    ax.fill_between(drawdown.index, drawdown.values, 0, alpha=0.35, color="red")
    ax.plot(drawdown.index, drawdown.values, color="red", linewidth=0.8)
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.grid(True, alpha=0.3)

    # Panel 3: Stacked allocation over time
    ax = axes[2]
    result.weights.plot.area(ax=ax, linewidth=0, alpha=0.8)
    ax.set_ylabel("Allocation")
    ax.set_xlabel("Date")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_correlation(
    prices: pd.DataFrame,
    title: str = "Asset Correlations",
) -> plt.Figure:
    """Heatmap of pairwise return correlations between assets."""
    corr = prices.pct_change().corr()
    tickers = list(corr.columns)
    n = len(tickers)

    fig, ax = plt.subplots(figsize=(max(6, n * 1.2), max(5, n)))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdYlGn", aspect="auto")
    plt.colorbar(im, ax=ax, label="Pearson correlation")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tickers, rotation=45, ha="right")
    ax.set_yticklabels(tickers)

    for i in range(n):
        for j in range(n):
            val = corr.iloc[i, j]
            color = "white" if abs(val) > 0.65 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=color)

    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_sizing_comparison(
    results: dict[str, BacktestResult],
    title: str = "Position Sizing Comparison",
) -> plt.Figure:
    """2-panel chart: equity curves and absolute position sizes across sizing methods."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Panel 1: Equity curves
    ax = axes[0]
    for (name, result), color in zip(results.items(), colors):
        ax.plot(result.equity_curve, label=name, linewidth=1.3, color=color)
    first = next(iter(results.values()))
    ax.plot(first.benchmark_equity, label="Buy & Hold", linestyle="--",
            linewidth=1.0, alpha=0.6, color="gray")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: Absolute position size over time
    ax = axes[1]
    for (name, result), color in zip(results.items(), colors):
        ax.plot(result.positions.abs(), label=name, linewidth=0.9,
                alpha=0.75, color=color)
    ax.set_ylabel("|Position size|")
    ax.set_xlabel("Date")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_walkforward(result: "WalkForwardResult", title: str = "Walk-Forward Optimization") -> plt.Figure:  # noqa: F821
    """3-panel walk-forward chart.

    Panel 1 — Equity curves: OOS (honest), naive fixed-params, and buy-and-hold.
    Panel 2 — Parameter selected per window (shows stability vs. instability).
    Panel 3 — In-sample vs. out-of-sample metric per window (shows overfitting gap).
    """
    from quant_backtest.walkforward import _metric_attr  # avoid circular at module level

    windows = result.windows
    n = len(windows)
    test_starts = [w.test_start for w in windows]
    attr = _metric_attr(result.metric)

    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # ── Panel 1: Equity curves ───────────────────────────────────────────────
    ax = axes[0]
    ax.plot(result.equity_curve,     label="Walk-forward OOS (honest)", linewidth=1.6)
    ax.plot(result.naive_equity,     label=f"Naive fixed params {result.naive_params}",
            linewidth=1.2, linestyle="--", alpha=0.8)
    ax.plot(result.benchmark_equity, label="Buy & Hold", linewidth=1.0,
            linestyle=":", alpha=0.7, color="gray")

    # Shade train/test windows alternately so the windows are visible
    for i, w in enumerate(windows):
        ax.axvspan(w.test_start, w.test_end, alpha=0.04,
                   color="green" if i % 2 == 0 else "blue")

    ax.set_ylabel("Portfolio Value ($)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Panel 2: Parameter stability ─────────────────────────────────────────
    ax = axes[1]
    param_names = list(result.param_grid.keys())
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, param in enumerate(param_names):
        values = [w.best_params[param] for w in windows]
        ax.step(test_starts, values, where="post",
                label=param, linewidth=1.4, color=colors[i % len(colors)])
        # Mark grid candidates as light horizontal lines
        for candidate in result.param_grid[param]:
            ax.axhline(candidate, color=colors[i % len(colors)],
                       linewidth=0.4, linestyle="--", alpha=0.3)

    ax.set_ylabel("Selected parameter value")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Panel 3: IS vs OOS metric per window ─────────────────────────────────
    ax = axes[2]
    is_vals  = [w.in_sample_metric for w in windows]
    oos_vals = [getattr(w.out_of_sample_result, attr) for w in windows]
    x = np.arange(n)
    width = 0.38

    ax.bar(x - width / 2, is_vals,  width, label=f"In-sample {result.metric}",
           color="steelblue", alpha=0.8)
    ax.bar(x + width / 2, oos_vals, width, label=f"OOS {result.metric}",
           color="tomato", alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"W{i+1}" for i in range(n)], fontsize=7)
    ax.set_xlabel("Window")
    ax.set_ylabel(result.metric.capitalize())
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    return fig
