"""
Data quality check for stock price data.
Checks: missing values, basic statistics, data shape, and integrity issues.

Reads the us_stocks_daily_prices.csv produced by download_multi_us_stocks.py.
Works with any stock price CSV that has: symbol, date, open, high, low, close, volume.
"""
import pandas as pd
import numpy as np

# ── Configuration ──────────────────────────────────────────────
INPUT_FILE = "us_stocks_daily_prices.csv"


def check_data_quality(df: pd.DataFrame) -> None:
    print("=" * 70)
    print("STOCK PRICE DATA QUALITY REPORT")
    print("=" * 70)

    # ── 1. Data Shape ─────────────────────────────────────────
    print("\n[1] DATA SHAPE")
    print(f"    Rows: {df.shape[0]}")
    print(f"    Columns: {df.shape[1]}")
    print(f"    Column names: {list(df.columns)}")
    print(f"    Data types:\n{df.dtypes.to_string()}")

    # ── 2. Missing Values ────────────────────────────────────
    print("\n[2] MISSING VALUES")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        "missing_count": missing,
        "missing_pct": missing_pct,
    })
    if missing.sum() == 0:
        print("    No missing values found.")
    else:
        print(missing_df[missing_df["missing_count"] > 0].to_string())

    # ── 3. Basic Statistics ───────────────────────────────────
    print("\n[3] BASIC STATISTICS (numeric columns)")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        print(df[numeric_cols].describe().round(4).to_string())
    else:
        print("    No numeric columns found.")

    # ── 4. Per-Symbol Statistics ──────────────────────────────
    if "symbol" in df.columns:
        print("\n[4] PER-SYMBOL SUMMARY")
        print(f"    Unique symbols: {df['symbol'].nunique()}")
        print(f"    Symbols: {sorted(df['symbol'].unique())}")
        print(f"\n    Row counts per symbol:")
        print(df.groupby("symbol").size().to_string())

        print(f"\n    Close price summary per symbol:")
        if "close" in df.columns:
            close_summary = df.groupby("symbol")["close"].agg(
                ["count", "min", "max", "mean", "std"]
            ).round(4)
            print(close_summary.to_string())

    # ── 5. Date Range & Continuity ───────────────────────────
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        print("\n[5] DATE RANGE & CONTINUITY")
        print(f"    Overall: {df['date'].min().date()} to {df['date'].max().date()}")
        print(f"    Total calendar days: {(df['date'].max() - df['date'].min()).days + 1}")

        if "symbol" in df.columns:
            print(f"\n    Per-symbol date ranges:")
            for sym, group in df.groupby("symbol"):
                dates = group["date"].sort_values()
                expected = pd.bdate_range(dates.min(), dates.max())
                missing_days = len(expected.difference(dates))
                print(f"      {sym}: {dates.min().date()} to {dates.max().date()} "
                      f"| {len(dates)} rows | {missing_days} missing trading days")

    # ── 6. Data Integrity Checks ──────────────────────────────
    print("\n[6] DATA INTEGRITY CHECKS")
    issues = []

    # Check for duplicate rows
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        issues.append(f"Duplicate rows: {dup_count}")
    else:
        print("    [OK] No duplicate rows.")

    # Check high >= low
    if all(c in df.columns for c in ["high", "low"]):
        bad_hl = df[df["high"] < df["low"]]
        if len(bad_hl) > 0:
            issues.append(f"Rows where high < low: {len(bad_hl)}")
        else:
            print("    [OK] All high >= low.")

    # Check close within [low, high]
    if all(c in df.columns for c in ["close", "high", "low"]):
        bad_close = df[(df["close"] < df["low"]) | (df["close"] > df["high"])]
        if len(bad_close) > 0:
            issues.append(f"Rows where close outside [low, high]: {len(bad_close)}")
        else:
            print("    [OK] All close within [low, high].")

    # Check for negative prices
    price_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
    if price_cols:
        neg = (df[price_cols] < 0).sum().sum()
        if neg > 0:
            issues.append(f"Negative price values: {neg}")
        else:
            print("    [OK] No negative prices.")

    # Check for zero volume
    if "volume" in df.columns:
        zero_vol = (df["volume"] == 0).sum()
        if zero_vol > 0:
            issues.append(f"Zero-volume rows: {zero_vol}")
        else:
            print("    [OK] No zero-volume rows.")

    # Check for negative volume
    if "volume" in df.columns:
        neg_vol = (df["volume"] < 0).sum()
        if neg_vol > 0:
            issues.append(f"Negative volume rows: {neg_vol}")
        else:
            print("    [OK] No negative volume.")

    if issues:
        print(f"\n    [!] ISSUES FOUND:")
        for iss in issues:
            print(f"        - {iss}")
    else:
        print(f"\n    [OK] All integrity checks passed.")

    print("\n" + "=" * 70)
    print("END OF REPORT")
    print("=" * 70)


def main():
    print(f"Loading: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    check_data_quality(df)


if __name__ == "__main__":
    main()