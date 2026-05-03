import pandas as pd

def create_stock_features(df):
    # Moving averages
    df["ma_5"] = df["close"].rolling(5).mean()
    df["ma_10"] = df["close"].rolling(10).mean()
    df["ma_50"] = df["close"].rolling(50).mean()

    # Returns
    df["returns"] = df["close"].pct_change()

    # Volatility
    df["volatility"] = df["returns"].rolling(10).std()

    # Volume change
    df["volume_change"] = df["volume"].pct_change()

    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))

    # MACD
    df['ema12'] = df['close'].ewm(span=12).mean()
    df['ema26'] = df['close'].ewm(span=26).mean()
    df['macd'] = df['ema12'] - df['ema26']

    # Trend
    df["trend"] = df["close"] - df["ma_10"]

    # Target
    df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)

    df.dropna(inplace=True)

    return df

def merge_data(stock_df, sentiment_df):
    return pd.merge(stock_df, sentiment_df, on="date", how="left").fillna(0)