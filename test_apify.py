
import os
from dotenv import load_dotenv
from apify_client import ApifyClient

load_dotenv()

token = os.getenv("APIFY_API_TOKEN")

if not token:
    print("ERROR: Apify token not found.")
else:
    try:
        client = ApifyClient(token)
        user = client.user("me").get()

        print("APIFY CONNECTION SUCCESSFUL!")
        print("Account authentication verified!")

    except Exception as e:
        print("APIFY CONNECTION ERROR:", e)
