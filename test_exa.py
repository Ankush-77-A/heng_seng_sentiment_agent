
import requests

url = "https://api.gdeltproject.org/api/v2/doc/doc"

params = {
    "query": '"Hong Kong stock market"',
    "mode": "ArtList",
    "format": "json",
    "maxrecords": 5,
    "timespan": "7d",
    "sort": "DateDesc"
}

try:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    print("GDELT CONNECTION SUCCESSFUL!")

    for article in data.get("articles", []):
        print("\nTitle:", article.get("title"))
        print("URL:", article.get("url"))
        print("Date:", article.get("seendate"))

except Exception as e:
    print("GDELT ERROR:", e)
