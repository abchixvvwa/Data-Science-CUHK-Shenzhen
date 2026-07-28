"""
Download Apple (AAPL) daily prices from 2025-07-01 to 2026-06-30 using akshare.

Uses ak.stock_us_daily() which fetches from Sina Finance — reliable and no
connection issues. (ak.stock_us_hist() uses East Money which is often flaky.)
"""
import akshare as ak
import pandas as pd

# ── Configuration ──────────────────────────────────────────────
SYMBOL = "AAPL"
START_DATE = "2025-07-01"
END_DATE = "2026-06-30"
OUTPUT_FILE = "aapl_daily_prices.csv"


def main():
    print(f"Downloading {SYMBOL} daily prices "
          f"from {START_DATE} to {END_DATE} via akshare (Sina Finance) ...")

    # ak.stock_us_daily pulls ALL historical data from Sina Finance.
    # adjust="qfq" gives forward-adjusted prices.
    df = ak.stock_us_daily(symbol=SYMBOL, adjust="qfq")

    if df is None or df.empty:
        print("No data returned.")
        return

    # The 'date' column holds the dates
    df["date"] = pd.to_datetime(df["date"])

    # Filter to requested date range
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)]
    df = df.sort_values("date").reset_index(drop=True)

    # Save to CSV
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"\nDone! Downloaded {len(df)} rows.")
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head().to_string(index=False))
    print(f"\nLast 5 rows:")
    print(df.tail().to_string(index=False))


if __name__ == "__main__":
    main()