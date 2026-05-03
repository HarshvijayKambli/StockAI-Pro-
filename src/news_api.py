import os
import pandas as pd
from newsapi import NewsApiClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

api_key = os.getenv("NEWS_API_KEY")

newsapi = NewsApiClient(api_key=api_key)


def get_news(stock):
    try:
        # Clean stock name (remove .NS)
        stock_name = stock.replace(".NS", "")

        articles = newsapi.get_everything(
        q=f"{stock_name} stock India",
        language="en",
        sort_by="publishedAt",
        page_size=10
    )

        data = []

        for a in articles["articles"]:
            data.append({
                "date": a["publishedAt"],
                "news": a["title"]
            })

        df = pd.DataFrame(data)

        if df.empty:
            return pd.DataFrame(columns=["date", "news"])

        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        return df

    except Exception as e:
        print(f"❌ News API Error: {e}")
        return pd.DataFrame(columns=["date", "news"])