import os
import feedparser
import pandas as pd
from urllib.parse import quote

tickers = {
    "0700.HK": "Tencent",
    "9988.HK": "Alibaba",
    "3690.HK": "Meituan",
    "1810.HK": "Xiaomi",
    "0005.HK": "HSBC"
}

articles = []

for ticker, company in tickers.items():

    query = quote(f"{company} Hong Kong stock")
    rss_url = (
        "https://news.google.com/rss/search?q="
        + query
        + "&hl=en-HK&gl=HK&ceid=HK:en"
    )

    print("Fetching news for:", company)

    feed = feedparser.parse(rss_url)

    for entry in feed.entries[:10]:
        articles.append({
            "ticker": ticker,
            "company": company,
            "title": entry.get("title", ""),
            "url": entry.get("link", ""),
            "published": entry.get("published", ""),
            "source": entry.get("source", {}).get("title", "")
        })

if articles:
    df = pd.DataFrame(articles)

    os.makedirs("data/raw", exist_ok=True)

    df.to_csv(
        "data/raw/gdelt_news.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nNEWS COLLECTION SUCCESSFUL!")
    print("Total articles:", len(df))
    print("Saved: data/raw/gdelt_news.csv")

else:
    print("No articles found. Please check internet connection.")
