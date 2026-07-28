"""
Download daily prices for multiple US stocks (AAPL, MSFT, GOOGL)
from 2025-07-01 to 2026-06-30 using akshare, then combine into one DataFrame.

Uses ak.stock_us_daily() which fetches from Sina Finance — reliable and no
connection issues. (ak.stock_us_hist() uses East Money which is often flaky.)
"""
import time
import akshare as ak
import pandas as pd

# ── Configuration ──────────────────────────────────────────────
STOCKS = ["AAPL", "MSFT", "GOOGL"]
START_DATE = "2025-07-01"
END_DATE = "2026-06-30"
OUTPUT_FILE = "us_stocks_daily_prices.csv"


def download_one(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Download one stock's daily prices via akshare (Sina Finance)."""
    print(f"  Downloading {symbol} ...")
    df = ak.stock_us_daily(symbol=symbol, adjust="qfq")

    if df is None or df.empty:
        print(f"  Warning: no data for {symbol}.")
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= start) & (df["date"] <= end)]

    # Prepend symbol column
    df.insert(0, "symbol", symbol)
    df = df.sort_values("date").reset_index(drop=True)
    print(f"  {symbol}: {len(df)} rows.")
    return df


def main():
    print(f"Downloading daily prices for {STOCKS} "
          f"from {START_DATE} to {END_DATE} via akshare (Sina Finance) ...\n")

    frames = []
    for symbol in STOCKS:
        try:
            df = download_one(symbol, START_DATE, END_DATE)
            if not df.empty:
                frames.append(df)
        except Exception as e:
            print(f"  {symbol} FAILED: {type(e).__name__}: {e}")
        time.sleep(1)  # be polite between requests

    if not frames:
        print("\nNo data downloaded for any symbol.")
        return

    # ── Combine into one DataFrame ─────────────────────────────
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["date", "symbol"]).reset_index(drop=True)

    combined.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"Combined DataFrame: {len(combined)} rows, "
          f"{combined['symbol'].nunique()} symbols")
    print(f"Symbols: {sorted(combined['symbol'].unique())}")
    print(f"Date range: {combined['date'].min().date()} to "
          f"{combined['date'].max().date()}")
    print(f"\nRow counts per symbol:")
    print(combined.groupby("symbol").size().to_string())
    print(f"\nSaved to: {OUTPUT_FILE}")
    print(f"\nFirst 10 rows:")
    print(combined.head(10).to_string(index=False))


if __name__ == "__main__":
    main()