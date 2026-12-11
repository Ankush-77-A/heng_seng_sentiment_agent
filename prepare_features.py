
import os
import pandas as pd

# Load combined price and sentiment data
df = pd.read_csv("data/processed/combined_prices_sentiment.csv")

# Sort each company's records by date
df = df.sort_values(["Ticker", "Date"]).copy()

# Create next trading day's closing price as target
df["next_close"] = (
    df.groupby("Ticker")["Close"].shift(-1)
)

# Calculate next-day price direction
df["next_direction"] = (
    df.groupby("Ticker")["Close"]
    .shift(-1)
    .gt(df["Close"])
    .astype("Int64")
)

# Remove final row for each company (no next-day target)
df = df.dropna(subset=["next_close"])

# Save prepared dataset
os.makedirs("data/processed", exist_ok=True)

output_file = "data/processed/model_dataset.csv"
df.to_csv(output_file, index=False, encoding="utf-8-sig")

print("FEATURE PREPARATION SUCCESSFUL!")
print("Total records:", len(df))
print("Companies:", df["Company"].nunique())
print("Saved:", output_file)

print("\nSample:")
print(
    df[["Date", "Company", "Close", "next_close", "next_direction"]]
    .head(10)
    .to_string(index=False)
)
