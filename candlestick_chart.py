"""
Create candlestick charts for stock price data (open, high, low, close).
Uses matplotlib + mplfinance for candlestick rendering.

Generates:
  1. Single-stock candlestick chart (AAPL)
  2. Multi-stock candlestick chart (AAPL, MSFT, GOOGL) side by side
  3. Candlestick chart with volume bars

Reads us_stocks_daily_prices.csv produced by download_multi_us_stocks.py.
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import numpy as np

# ── Configuration ──────────────────────────────────────────────
INPUT_FILE = "us_stocks_daily_prices.csv"
OUTPUT_DIR = "."  # charts saved here
FONT = "DejaVu Sans"  # built-in matplotlib font

# Colors
COLOR_UP = "#26a69a"    # teal-green
COLOR_DOWN = "#ef5350"  # red
COLOR_WICK = "#64748b"


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV and return DataFrame with date as datetime."""
    df = pd.read_csv(filepath, parse_dates=["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df


def plot_candlestick(ax, df, title=""):
    """
    Draw a candlestick chart on the given axes.
    df must have columns: date, open, high, low, close
    """
    dates = mdates.date2num(df["date"])
    width = 0.6  # candle width in days

    for i, (_, row) in enumerate(df.iterrows()):
        date_num = dates[i]
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]

        # Determine color
        color = COLOR_UP if c >= o else COLOR_DOWN

        # Wick (high-low line)
        ax.vlines(date_num, l, h, color=color, linewidth=1, zorder=1)

        # Body (open-close rectangle)
        body_bottom = min(o, c)
        body_height = abs(c - o)
        if body_height == 0:
            body_height = 0.001  # min visible height for doji
        rect = Rectangle(
            (date_num - width / 2, body_bottom),
            width, body_height,
            facecolor=color, edgecolor=color, linewidth=0.5, zorder=2
        )
        ax.add_patch(rect)

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
    ax.tick_params(axis="x", labelrotation=30, labelsize=9)
    ax.set_ylabel("Price ($)", fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")


def plot_candlestick_with_volume(df, symbol, filepath):
    """Candlestick chart with volume bars below."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]},
        sharex=True
    )
    fig.subplots_adjust(hspace=0.05)

    plot_candlestick(ax1, df, f"{symbol} — Candlestick Chart")
    ax1.set_xlabel("")

    # Volume bars
    dates = mdates.date2num(df["date"])
    colors = [COLOR_UP if c >= o else COLOR_DOWN
              for o, c in zip(df["open"], df["close"])]
    ax2.bar(dates, df["volume"], width=0.6, color=colors, alpha=0.7)
    ax2.set_ylabel("Volume", fontsize=11)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.tick_params(axis="x", labelrotation=30, labelsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x/1e6:.0f}M")
    )

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


def plot_multi_candlestick(df, symbols, filepath):
    """Multiple candlestick charts side by side."""
    n = len(symbols)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6), squeeze=False)
    fig.suptitle("Candlestick Charts — OHLC Comparison",
                 fontsize=16, fontweight="bold", y=1.02)

    for i, sym in enumerate(symbols):
        sym_df = df[df["symbol"] == sym].reset_index(drop=True)
        plot_candlestick(axes[0][i], sym_df, sym)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath}")


def main():
    plt.rcParams["font.family"] = FONT

    print(f"Loading: {INPUT_FILE}")
    df = load_data(INPUT_FILE)
    symbols = sorted(df["symbol"].unique())
    print(f"Loaded {len(df)} rows, symbols: {symbols}\n")

    # ── 1. Single-stock candlestick with volume (AAPL) ────────
    print("[1] AAPL candlestick + volume ...")
    aapl = df[df["symbol"] == "AAPL"].reset_index(drop=True)
    plot_candlestick_with_volume(
        aapl, "AAPL", f"{OUTPUT_DIR}/candlestick_aapl.png"
    )

    # ── 2. Multi-stock side-by-side ───────────────────────────
    print("[2] Multi-stock candlestick comparison ...")
    plot_multi_candlestick(
        df, symbols, f"{OUTPUT_DIR}/candlestick_comparison.png"
    )

    # ── 3. Last 60 trading days zoom for each stock ───────────
    print("[3] Last 60 days zoom ...")
    fig, axes = plt.subplots(
        len(symbols), 1, figsize=(14, 4 * len(symbols)), sharex=False
    )
    for i, sym in enumerate(symbols):
        sym_df = df[df["symbol"] == sym].tail(60).reset_index(drop=True)
        plot_candlestick(axes[i], sym_df, f"{sym} — Last 60 Trading Days")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/candlestick_last60.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/candlestick_last60.png")

    print("\nDone! All candlestick charts generated.")


if __name__ == "__main__":
    main()