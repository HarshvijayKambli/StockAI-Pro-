from transformers import pipeline
import pandas as pd

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="ProsusAI/finbert"
)

def get_sentiment(text):
    result = sentiment_pipeline(text[:512])[0]
    label = result['label']
    score = result['score']

    if label == "positive":
        return score
    elif label == "negative":
        return -score
    return 0

def apply_sentiment(df):
    df["sentiment_score"] = df["news"].apply(get_sentiment)
    return df



def aggregate_sentiment(df):
    # Convert safely to datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Remove invalid values
    df = df.dropna(subset=["date"])

    # Keep only date (remove time)
    df["date"] = df["date"].dt.date

    return df.groupby("date")["sentiment_score"].mean().reset_index()