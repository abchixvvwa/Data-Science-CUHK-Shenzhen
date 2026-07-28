"""
Plot the Autocorrelation Function (ACF) for stock returns and squared returns.

- Returns ACF shows linear dependence in returns (market efficiency)
- Squared returns ACF shows volatility clustering (ARCH effects)

Uses statsmodels for ACF computation and matplotlib for plotting.
Reads us_stocks_daily_prices.csv produced by download_multi_us_stocks.py.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf
import warnings
warnings.filterwarnings("ignore")

# ── Configuration ──────────────────────────────────────────────
INPUT_FILE = "us_stocks_daily_prices.csv"
OUTPUT_FILE = "acf_stock_returns.png"
N_LAGS = 30           # number of lags to plot
SIGNIFICANCE = 0.05   # significance level for confidence bands
FONT = "DejaVu Sans"

COLORS = {"AAPL": "#3b82f6", "MSFT": "#10b981", "GOOGL": "#f59e0b"}


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns and squared returns per symbol."""
    results = []
    for symbol, group in df.groupby("symbol"):
        g = group.sort_values("date").copy()
        # Log returns: ln(P_t / P_{t-1})
        g["log_return"] = np.log(g["close"] / g["close"].shift(1))
        # Squared returns (proxy for volatility)
        g["squared_return"] = g["log_return"] ** 2
        # Drop first row (NaN from shift)
        g = g.dropna(subset=["log_return"])
        results.append(g[["symbol", "date", "log_return", "squared_return"]])
    return pd.concat(results, ignore_index=True)


def compute_acf(series: pd.Series, nlags: int) -> tuple:
    """Compute ACF values and confidence intervals."""
    values = series.dropna().values
    acf_vals, confint = acf(
        values, nlags=nlags, fft=True, alpha=SIGNIFICANCE,
        missing="drop"
    )
    # Confidence band (centered around 0)
    lower = confint[:, 0] - acf_vals
    upper = confint[:, 1] - acf_vals
    return acf_vals, lower, upper


def plot_acf_grid(returns_df: pd.DataFrame, nlags: int, filepath: str):
    """
    Create a grid of ACF plots:
      Row 1: Returns ACF for each symbol
      Row 2: Squared returns ACF for each symbol
    """
    symbols = sorted(returns_df["symbol"].unique())
    n_symbols = len(symbols)

    fig, axes = plt.subplots(
        2, n_symbols, figsize=(5 * n_symbols, 8), squeeze=False
    )
    fig.suptitle(
        "Autocorrelation Function (ACF) — Stock Returns & Squared Returns",
        fontsize=15, fontweight="bold", y=0.98
    )

    for col, symbol in enumerate(symbols):
        sym_data = returns_df[returns_df["symbol"] == symbol]
        color = COLORS.get(symbol, "#64748b")

        # ── Row 1: Returns ACF ────────────────────────────────
        ax_ret = axes[0][col]
        acf_ret, lower, upper = compute_acf(sym_data["log_return"], nlags)
        lags = np.arange(nlags + 1)

        # Stem plot
        ax_ret.vlines(lags, 0, acf_ret, color=color, linewidth=1.5)
        ax_ret.scatter(lags, acf_ret, color=color, s=20, zorder=3)

        # Confidence bands
        ax_ret.fill_between(
            lags, lower, upper, color=color, alpha=0.15, label="95% CI"
        )
        ax_ret.axhline(y=0, color="#475569", linewidth=0.8)

        ax_ret.set_title(f"{symbol} — Daily Returns", fontsize=12, fontweight="bold")
        ax_ret.set_xlabel("Lag", fontsize=10)
        ax_ret.set_ylabel("ACF", fontsize=10)
        ax_ret.set_ylim(-0.3, 0.3)
        ax_ret.set_xticks(lags[::5])
        ax_ret.grid(axis="y", alpha=0.3, linestyle="--")

        # ── Row 2: Squared Returns ACF ────────────────────────
        ax_sq = axes[1][col]
        acf_sq, lower_sq, upper_sq = compute_acf(
            sym_data["squared_return"], nlags
        )

        ax_sq.vlines(lags, 0, acf_sq, color=color, linewidth=1.5)
        ax_sq.scatter(lags, acf_sq, color=color, s=20, zorder=3)
        ax_sq.fill_between(
            lags, lower_sq, upper_sq, color=color, alpha=0.15, label="95% CI"
        )
        ax_sq.axhline(y=0, color="#475569", linewidth=0.8)

        ax_sq.set_title(
            f"{symbol} — Squared Returns", fontsize=12, fontweight="bold"
        )
        ax_sq.set_xlabel("Lag", fontsize=10)
        ax_sq.set_ylabel("ACF", fontsize=10)
        ax_sq.set_ylim(-0.1, 0.5)
        ax_sq.set_xticks(lags[::5])
        ax_sq.grid(axis="y", alpha=0.3, linestyle="--")

    # Legend
    axes[0][0].legend(fontsize=9, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


def print_ljung_box(returns_df: pd.DataFrame, nlags: int):
    """Print Ljung-Box test results for significance."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    print("\n" + "=" * 65)
    print("LJUNG-BOX TEST (are autocorrelations jointly significant?)")
    print("=" * 65)

    for symbol in sorted(returns_df["symbol"].unique()):
        sym_data = returns_df[returns_df["symbol"] == symbol]
        print(f"\n  {symbol}:")

        # Returns
        lb_ret = acorr_ljungbox(
            sym_data["log_return"].dropna(), lags=[nlags], return_df=True
        )
        print(f"    Returns:      Q={lb_ret['lb_stat'].values[0]:.2f}, "
              f"p-value={lb_ret['lb_pvalue'].values[0]:.4f}", end="")
        print(" ***" if lb_ret['lb_pvalue'].values[0] < 0.05 else "")

        # Squared returns
        lb_sq = acorr_ljungbox(
            sym_data["squared_return"].dropna(), lags=[nlags], return_df=True
        )
        print(f"    Sq. Returns:  Q={lb_sq['lb_stat'].values[0]:.2f}, "
              f"p-value={lb_sq['lb_pvalue'].values[0]:.4f}", end="")
        print(" ***" if lb_sq['lb_pvalue'].values[0] < 0.05 else "")

    print("\n  *** = significant at 5% level (reject no-autocorrelation null)")
    print("=" * 65)


def main():
    plt.rcParams["font.family"] = FONT

    print(f"Loading: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    print(f"Loaded {len(df)} rows, {df['symbol'].nunique()} symbols.\n")

    # Compute returns
    print("Computing log returns and squared returns ...")
    returns_df = compute_returns(df)
    print(f"  {len(returns_df)} return observations.\n")

    # Summary statistics for returns
    print("Returns summary:")
    summary = returns_df.groupby("symbol")["log_return"].agg(
        ["count", "mean", "std", "min", "max"]
    ).round(6)
    print(summary.to_string())

    # Plot ACF
    print(f"\nPlotting ACF with {N_LAGS} lags ...")
    plot_acf_grid(returns_df, N_LAGS, OUTPUT_FILE)

    # Ljung-Box test
    print_ljung_box(returns_df, N_LAGS)

    print(f"\nDone! Chart saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()