
import os
import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClient

load_dotenv()

APIFY_TOKEN = os.getenv("APIFY_API_TOKEN")
ACTOR_ID = "claude_code_reviewer/lihkg-scraper-en"

if not APIFY_TOKEN:
    raise ValueError("APIFY_API_TOKEN not found in .env")

client = ApifyClient(APIFY_TOKEN)

# Small test: fetch only 2 Tencent discussions
run_input = {
    "mode": "search",
    "maxItems": 2,
    "keywords": ["Tencent", "騰訊", "0700"],
    "order": "desc_create_time",
    "dateFrom": "10d",
    "aiLabels": False,
    "onlyNew": False,
    "proxyConfiguration": {
        "useApifyProxy": True
    }
}

print("Starting LIHKG scraper test...")

# This starts an Apify actor run and may consume account usage.
run = client.actor(ACTOR_ID).call(run_input=run_input)

if not run:
    raise RuntimeError("Apify actor run did not return a result.")

items = list(client.dataset(run.default_dataset_id).iterate_items())

if not items:
    print("No LIHKG posts returned.")
else:
    df = pd.DataFrame(items)
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv(
        "data/raw/lihkg_posts.csv",
        index=False,
        encoding="utf-8-sig"
    )
    print("Posts collected:", len(df))
    print("Saved: data/raw/lihkg_posts.csv")
    print("Columns:", list(df.columns))

print("LIHKG scraper test finished.")
