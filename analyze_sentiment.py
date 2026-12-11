
import os
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Load collected news
input_file = "data/raw/gdelt_news.csv"

df = pd.read_csv(input_file)

# Initialize sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# Calculate sentiment score
def get_sentiment(text):
    score = analyzer.polarity_scores(str(text))["compound"]

    if score >= 0.05:
        label = "Positive"
    elif score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return pd.Series([score, label])

# Analyze headlines
df[["sentiment_score", "sentiment"]] = df["title"].apply(
    get_sentiment
)

# Save results
os.makedirs("data/processed", exist_ok=True)

output_file = "data/processed/news_sentiment.csv"

df.to_csv(output_file, index=False, encoding="utf-8-sig")

# Display summary
print("SENTIMENT ANALYSIS SUCCESSFUL!")

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

print("\nAverage Sentiment by Company:")
print(
    df.groupby("company")["sentiment_score"]
    .mean()
    .round(3)
)

print("\nSaved:", output_file)
