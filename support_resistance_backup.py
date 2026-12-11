support_resistance_backup.py
support_resistance.py
import pandas as pd
import numpy as np
import os

tickers = {
    "0700.HK": "Tencent",
    "9988.HK": "Alibaba",
    "3690.HK": "Meituan",
    "1810.HK": "Xiaomi",
    "0005.HK": "HSBC"
}

def detect_levels(df, window=5, tolerance=0.02):
    df = df.copy()

    # Identify local highs and lows
    df["Support_Candidate"] = (
        df["Low"] == df["Low"].rolling(window * 2 + 1, center=True).min()
    )

    df["Resistance_Candidate"] = (
        df["High"] == df["High"].rolling(window * 2 + 1, center=True).max()
    )

    support_levels = df.loc[df["Support_Candidate"], "Low"].dropna().tolist()
    resistance_levels = df.loc[df["Resistance_Candidate"], "High"].dropna().tolist()

    current_price = df["Close"].iloc[-1]

    # Keep only relevant nearby levels
    support_levels = [
        x for x in support_levels
        if x < current_price and (current_price - x) / current_price <= tolerance
    ]

    resistance_levels = [
        x for x in resistance_levels
        if x > current_price and (x - current_price) / current_price <= tolerance
    ]

    support = max(support_levels) if support_levels else np.nan
    resistance = min(resistance_levels) if resistance_levels else np.nan

    return support, resistance


results = []

for ticker, company in tickers.items():
    file_path = f"data/raw/{ticker.replace('.', '_')}_prices.csv"

    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        continue

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    support, resistance = detect_levels(df)

    current_price = df["Close"].iloc[-1]

    results.append({
        "Ticker": ticker,
        "Company": company,
        "Current_Price": round(current_price, 2),
        "Support": round(support, 2) if not np.isnan(support) else None,
        "Resistance": round(resistance, 2) if not np.isnan(resistance) else None
    })

result_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("SUPPORT & RESISTANCE ANALYSIS")
print("=" * 70)
print(result_df.to_string(index=False))

os.makedirs("data/processed", exist_ok=True)
result_df.to_csv(
    "data/processed/support_resistance.csv",
    index=False
)

print("\nSaved: data/processed/support_resistance.csv")