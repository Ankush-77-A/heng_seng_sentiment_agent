
import os
import yfinance as yf
import pandas as pd

tickers = {
    "0700.HK": "Tencent",
    "9988.HK": "Alibaba",
    "3690.HK": "Meituan",
    "1810.HK": "Xiaomi",
    "0005.HK": "HSBC"
}

os.makedirs("data/raw", exist_ok=True)

for ticker, company in tickers.items():

    print("Downloading:", company)

    try:
        stock = yf.Ticker(ticker)

        df = stock.history(period="2y", interval="1d")

        if df.empty:
            print("No data found:", ticker)
            continue

        df = df.reset_index()

        df["Ticker"] = ticker
        df["Company"] = company

        filename = f"data/raw/{ticker.replace('.', '_')}_prices.csv"

        df.to_csv(filename, index=False)

        print("Saved:", filename)
        print("Rows:", len(df))

    except Exception as e:
        print("Error for", ticker, ":", e)

print("\nPRICE DATA COLLECTION FINISHED!")
