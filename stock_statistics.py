"""
Calculate basic statistics (mean, std, min, max) for stock price data
and display in a formatted table.

Reads us_stocks_daily_prices.csv. Computes stats per symbol and overall,
for open, high, low, close, and volume.
"""
import pandas as pd
import numpy as np

# ── Configuration ──────────────────────────────────────────────
INPUT_FILE = "us_stocks_daily_prices.csv"
OUTPUT_FILE = "stock_statistics.csv"

PRICE_COLS = ["open", "high", "low", "close", "volume"]


def calc_stats(df: pd.DataFrame, group_col: str = None) -> pd.DataFrame:
    """
    Calculate mean, std, min, max for price columns.
    If group_col is given, compute per group.
    """
    def _stats(group):
        rows = []
        for col in PRICE_COLS:
            if col not in group.columns:
                continue
            rows.append({
                "column": col,
                "count": int(group[col].count()),
                "mean": group[col].mean(),
                "std": group[col].std(),
                "min": group[col].min(),
                "max": group[col].max(),
            })
        return pd.DataFrame(rows)

    if group_col and group_col in df.columns:
        results = []
        for name, group in df.groupby(group_col):
            stats = _stats(group)
            stats.insert(0, group_col, name)
            results.append(stats)
        return pd.concat(results, ignore_index=True)
    else:
        return _stats(df)


def format_table(df: pd.DataFrame, title: str) -> None:
    """Pretty-print a DataFrame as a formatted table."""
    print(f"\n{'─' * 90}")
    print(f" {title}")
    print(f"{'─' * 90}")
    # Format floats to 2 decimal places, volume to 0 decimals
    formatted = df.copy()
    for col in ["mean", "std", "min", "max"]:
        if col in formatted.columns:
            formatted[col] = formatted[col].apply(
                lambda x: f"{x:,.2f}" if pd.notna(x) else "N/A"
            )
    if "count" in formatted.columns:
        formatted["count"] = formatted["count"].apply(lambda x: f"{int(x):,}")
    print(formatted.to_string(index=False))
    print(f"{'─' * 90}")


def main():
    print(f"Loading: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    print(f"Loaded {len(df)} rows, {df['symbol'].nunique()} symbols.\n")

    # ── Overall statistics ────────────────────────────────────
    overall_stats = calc_stats(df)
    format_table(overall_stats, "OVERALL STATISTICS (All Symbols Combined)")

    # ── Per-symbol statistics ─────────────────────────────────
    per_symbol = calc_stats(df, group_col="symbol")
    format_table(per_symbol, "PER-SYMBOL STATISTICS")

    # ── Close price comparison table ──────────────────────────
    print(f"\n{'─' * 90}")
    print(f" CLOSE PRICE SUMMARY (quick comparison)")
    print(f"{'─' * 90}")
    close_summary = df.groupby("symbol")["close"].agg(
        ["count", "mean", "std", "min", "max"]
    ).round(2)
    close_summary.columns = ["rows", "mean", "std", "min", "max"]
    print(close_summary.to_string())
    print(f"{'─' * 90}")

    # ── Save to CSV ───────────────────────────────────────────
    per_symbol.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\nStatistics saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()