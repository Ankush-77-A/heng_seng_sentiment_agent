
import os
import glob
import pandas as pd

# Load news with sentiment scores
news = pd.read_csv("data/processed/news_sentiment.csv")

# Convert news timestamps to Hong Kong dates
news["Date"] = (
    pd.to_datetime(news["published"], utc=True, errors="coerce")
    .dt.tz_convert("Asia/Hong_Kong")
    .dt.date
)

# Remove records without valid dates
news = news.dropna(subset=["Date"])

# Aggregate daily sentiment for each stock
daily_sentiment = (
    news.groupby(["ticker", "Date"])
    .agg(
        news_count=("title", "count"),
        avg_sentiment=("sentiment_score", "mean"),
        positive_news=("sentiment", lambda x: (x == "Positive").sum()),
        negative_news=("sentiment", lambda x: (x == "Negative").sum())
    )
    .reset_index()
)
daily_sentiment = daily_sentiment.rename(
    columns={"ticker": "Ticker"}
)
# Load and combine all five companies' price data
price_files = glob.glob("data/raw/*_prices.csv")

all_prices = []

for file in price_files:
    prices = pd.read_csv(file)

    prices["Date"] = (
        pd.to_datetime(prices["Date"], utc=True)
        .dt.tz_convert("Asia/Hong_Kong")
        .dt.date
    )

    all_prices.append(prices)

prices_df = pd.concat(all_prices, ignore_index=True)

# Align price data with daily news sentiment
combined = prices_df.merge(
    daily_sentiment,
    on=["Ticker", "Date"],
    how="left"
)

# Fill dates without news
combined["news_count"] = combined["news_count"].fillna(0)
combined["avg_sentiment"] = combined["avg_sentiment"].fillna(0)
combined["positive_news"] = combined["positive_news"].fillna(0)
combined["negative_news"] = combined["negative_news"].fillna(0)

# Save combined dataset
os.makedirs("data/processed", exist_ok=True)

output_file = "data/processed/combined_prices_sentiment.csv"

combined.to_csv(output_file, index=False, encoding="utf-8-sig")

print("NEWS AND PRICE ALIGNMENT SUCCESSFUL!")
print("Total records:", len(combined))
print("Companies:", combined["Company"].nunique())
print("Records with news:", (combined["news_count"] > 0).sum())
print("Saved:", output_file)
