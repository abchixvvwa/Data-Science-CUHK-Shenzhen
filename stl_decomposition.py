"""
Perform STL (Seasonal-Trend decomposition using Loess) on stock returns.

Steps:
  1. Compute daily log returns from closing prices
  2. Identify seasonal period via ACF + domain knowledge
     (5 = weekly trading cycle, 21 = monthly, 63 = quarterly)
  3. Run STL decomposition for each candidate period
  4. Visualize trend, seasonal, and remainder components
  5. Calculate strength measures:
       - Trend strength:   F_T = max(0, 1 - Var(R) / Var(T+R))
       - Seasonal strength: F_S = max(0, 1 - Var(R) / Var(S+R))

Reads us_stocks_daily_prices.csv produced by download_multi_us_stocks.py.
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

warnings.filterwarnings("ignore")

# ── Configuration ──────────────────────────────────────────────
INPUT_FILE = "us_stocks_daily_prices.csv"
OUTPUT_FILE = "stl_decomposition.png"
FONT = "DejaVu Sans"

COLORS = {"AAPL": "#3b82f6", "MSFT": "#10b981", "GOOGL": "#f59e0b"}

# Candidate seasonal periods (trading-day cycles)
#   5  ≈ weekly   (5 trading days per week)
#   21 ≈ monthly  (~21 trading days per month)
#   63 ≈ quarterly (~63 trading days per quarter)
CANDIDATE_PERIODS = [5, 21, 63]


# ── Data ───────────────────────────────────────────────────────
def load_returns(filepath: str) -> pd.DataFrame:
    """Load CSV and compute daily log returns per symbol."""
    df = pd.read_csv(filepath, parse_dates=["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    results = []
    for symbol, group in df.groupby("symbol"):
        g = group.copy()
        g["log_return"] = np.log(g["close"] / g["close"].shift(1))
        g = g.dropna(subset=["log_return"])
        results.append(g[["symbol", "date", "log_return"]])
    return pd.concat(results, ignore_index=True)


# ── Seasonal Period Identification ─────────────────────────────
def identify_seasonal_period(series: pd.Series, candidate_periods: list) -> dict:
    """
    Use ACF to identify the seasonal period.
    For each candidate period, check the ACF value at that lag.
    Also incorporates domain knowledge for interpretation.
    """
    values = series.dropna().values
    max_lag = max(candidate_periods) + 5
    acf_vals, confint = acf(values, nlags=max_lag, fft=True, alpha=0.05, missing="drop")

    # Significance threshold
    sig_threshold = 1.96 / np.sqrt(len(values))

    results = {}
    for period in candidate_periods:
        acf_val = acf_vals[period]
        is_significant = abs(acf_val) > sig_threshold
        results[period] = {
            "acf_value": round(float(acf_val), 4),
            "significant": bool(is_significant),
            "threshold": round(float(sig_threshold), 4),
        }
    return results


def select_best_period(acf_results: dict) -> int:
    """Select the period with the highest significant ACF, else default to 5."""
    best_period = 5
    best_acf = 0
    for period, info in acf_results.items():
        if info["significant"] and abs(info["acf_value"]) > abs(best_acf):
            best_acf = info["acf_value"]
            best_period = period
    return best_period


# ── STL Decomposition ──────────────────────────────────────────
def run_stl(series: pd.Series, period: int) -> dict:
    """
    Run STL decomposition.
    Returns dict with trend, seasonal, remainder components and strength measures.
    """
    stl = STL(series, period=period, robust=True)
    result = stl.fit()

    trend = result.trend
    seasonal = result.seasonal
    remainder = result.resid

    # ── Strength measures (Cleveland et al.) ──
    # Trend strength: F_T = max(0, 1 - Var(R) / Var(T + R))
    var_R = np.nanvar(remainder)
    var_TR = np.nanvar(trend + remainder)
    trend_strength = max(0, 1 - var_R / var_TR) if var_TR > 0 else 0

    # Seasonal strength: F_S = max(0, 1 - Var(R) / Var(S + R))
    var_SR = np.nanvar(seasonal + remainder)
    seasonal_strength = max(0, 1 - var_R / var_SR) if var_SR > 0 else 0

    return {
        "trend": trend,
        "seasonal": seasonal,
        "remainder": remainder,
        "trend_strength": round(float(trend_strength), 4),
        "seasonal_strength": round(float(seasonal_strength), 4),
    }


# ── Visualization ──────────────────────────────────────────────
def plot_stl_decomposition(returns_df: pd.DataFrame, stl_results: dict,
                           periods_used: dict, filepath: str):
    """
    Plot STL decomposition results for all stocks.
    Each stock gets a column with 4 rows: observed, trend, seasonal, remainder.
    """
    symbols = sorted(returns_df["symbol"].unique())
    n_symbols = len(symbols)
    n_rows = 4  # observed, trend, seasonal, remainder

    fig, axes = plt.subplots(
        n_rows, n_symbols, figsize=(6 * n_symbols, 2.5 * n_rows),
        squeeze=False
    )

    fig.suptitle(
        "STL Decomposition of Stock Log Returns",
        fontsize=15, fontweight="bold", y=0.99
    )

    row_labels = ["Observed\n(Log Return)", "Trend", "Seasonal", "Remainder"]

    for col, symbol in enumerate(symbols):
        sym_data = returns_df[returns_df["symbol"] == symbol].reset_index(drop=True)
        dates = sym_data["date"]
        observed = sym_data["log_return"]
        stl = stl_results[symbol]
        period = periods_used[symbol]
        color = COLORS.get(symbol, "#64748b")

        components = [
            (observed, f"{symbol}\n(Period={period})", color),
            (stl["trend"], f"Trend\nF_T={stl['trend_strength']:.2f}", color),
            (stl["seasonal"], f"Seasonal\nF_S={stl['seasonal_strength']:.2f}", color),
            (stl["remainder"], "Remainder", "#94a3b8"),
        ]

        for row, (comp, label, c) in enumerate(components):
            ax = axes[row][col]
            ax.plot(dates, comp, color=c, linewidth=0.8)
            ax.axhline(y=0, color="#475569", linewidth=0.5, linestyle="-")
            ax.set_ylabel(label, fontsize=9)
            ax.grid(axis="y", alpha=0.3, linestyle="--")
            ax.tick_params(axis="x", labelsize=8, rotation=30)
            ax.tick_params(axis="y", labelsize=8)

            if row == 0:
                ax.set_title(label, fontsize=11, fontweight="bold")
            if row < n_rows - 1:
                ax.set_xticklabels([])

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


def plot_seasonal_acf(returns_df: pd.DataFrame, filepath: str):
    """Plot ACF focusing on seasonal lags to visualize period identification."""
    symbols = sorted(returns_df["symbol"].unique())
    max_lag = 70

    fig, axes = plt.subplots(1, len(symbols), figsize=(6 * len(symbols), 4), squeeze=False)

    for col, symbol in enumerate(symbols):
        sym_data = returns_df[returns_df["symbol"] == symbol]
        values = sym_data["log_return"].dropna().values
        acf_vals, confint = acf(values, nlags=max_lag, fft=True, alpha=0.05, missing="drop")
        lags = np.arange(max_lag + 1)
        sig_threshold = 1.96 / np.sqrt(len(values))

        ax = axes[0][col]
        color = COLORS.get(symbol, "#64748b")

        ax.vlines(lags, 0, acf_vals, color=color, linewidth=1.2)
        ax.scatter(lags, acf_vals, color=color, s=15, zorder=3)

        # Confidence band
        ax.fill_between(lags, -sig_threshold, sig_threshold, color=color, alpha=0.1)

        # Mark candidate periods
        for p in CANDIDATE_PERIODS:
            if p <= max_lag:
                ax.axvline(x=p, color="#ef4444", linewidth=0.8, linestyle="--", alpha=0.5)
                ax.annotate(f"p={p}", (p, ax.get_ylim()[1]*0.85),
                           fontsize=7, color="#ef4444", ha="center")

        ax.axhline(y=0, color="#475569", linewidth=0.5)
        ax.set_title(f"{symbol} — ACF (Seasonal Lags)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Lag", fontsize=10)
        ax.set_ylabel("ACF", fontsize=10)
        ax.set_ylim(-0.2, 0.2)
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


# ── Main ───────────────────────────────────────────────────────
def main():
    plt.rcParams["font.family"] = FONT

    print(f"Loading: {INPUT_FILE}")
    returns_df = load_returns(INPUT_FILE)
    symbols = sorted(returns_df["symbol"].unique())
    print(f"Loaded {len(returns_df)} return observations, symbols: {symbols}\n")

    # ── Step 1: Identify seasonal period ──────────────────────
    print("=" * 65)
    print("STEP 1: SEASONAL PERIOD IDENTIFICATION")
    print("=" * 65)
    print(f"\nCandidate periods (domain knowledge):")
    print(f"  5  = weekly  (5 trading days/week)")
    print(f"  21 = monthly (~21 trading days/month)")
    print(f"  63 = quarterly (~63 trading days/quarter)")
    print(f"\nACF analysis at candidate lags:")

    periods_used = {}
    for symbol in symbols:
        sym_data = returns_df[returns_df["symbol"] == symbol]
        acf_results = identify_seasonal_period(
            sym_data["log_return"], CANDIDATE_PERIODS
        )
        best_period = select_best_period(acf_results)
        periods_used[symbol] = best_period

        print(f"\n  {symbol} (threshold={list(acf_results.values())[0]['threshold']}):")
        for period, info in acf_results.items():
            sig = "*** significant" if info["significant"] else "not significant"
            print(f"    Lag {period:2d}: ACF={info['acf_value']:+.4f}  {sig}")
        print(f"  → Selected period: {best_period}")

    # ── Step 2: Plot seasonal ACF ─────────────────────────────
    print(f"\n{'=' * 65}")
    print("STEP 2: ACF PLOT (SEASONAL LAGS)")
    print("=" * 65)
    plot_seasonal_acf(returns_df, "acf_seasonal_identification.png")

    # ── Step 3: STL Decomposition ─────────────────────────────
    print(f"\n{'=' * 65}")
    print("STEP 3: STL DECOMPOSITION")
    print("=" * 65)

    stl_results = {}
    for symbol in symbols:
        sym_data = returns_df[returns_df["symbol"] == symbol].reset_index(drop=True)
        period = periods_used[symbol]

        stl = run_stl(sym_data["log_return"], period)
        stl_results[symbol] = stl

        print(f"\n  {symbol} (period={period}):")
        print(f"    Trend strength   F_T = {stl['trend_strength']:.4f}")
        print(f"    Seasonal strength F_S = {stl['seasonal_strength']:.4f}")

        # Interpretation
        if stl["trend_strength"] > 0.8:
            print(f"    → Strong trend component")
        elif stl["trend_strength"] > 0.5:
            print(f"    → Moderate trend component")
        else:
            print(f"    → Weak trend component")

        if stl["seasonal_strength"] > 0.8:
            print(f"    → Strong seasonality")
        elif stl["seasonal_strength"] > 0.5:
            print(f"    → Moderate seasonality")
        else:
            print(f"    → Weak seasonality")

    # ── Step 4: Visualize ─────────────────────────────────────
    print(f"\n{'=' * 65}")
    print("STEP 4: VISUALIZATION")
    print("=" * 65)
    plot_stl_decomposition(returns_df, stl_results, periods_used, OUTPUT_FILE)

    # ── Summary table ─────────────────────────────────────────
    print(f"\n{'=' * 65}")
    print("SUMMARY: STL STRENGTH MEASURES")
    print("=" * 65)
    print(f"\n{'Symbol':<8} {'Period':<8} {'Trend Strength':<18} {'Seasonal Strength':<18}")
    print("-" * 52)
    for symbol in symbols:
        stl = stl_results[symbol]
        print(f"{symbol:<8} {periods_used[symbol]:<8} "
              f"{stl['trend_strength']:<18.4f} {stl['seasonal_strength']:<18.4f}")

    print(f"\nNote: Strength ranges from 0 (none) to 1 (perfect).")
    print(f"  F_T > 0.8 = strong trend, F_S > 0.8 = strong seasonality")
    print(f"\nDone! Charts saved to: {OUTPUT_FILE}, acf_seasonal_identification.png")


if __name__ == "__main__":
    main()