def multi_horizon_predictions(df):

    df["target_1d"] = (df["close"].shift(-1) > df["close"]).astype(int)
    df["target_5d"] = (df["close"].shift(-5) > df["close"]).astype(int)
    df["target_10d"] = (df["close"].shift(-10) > df["close"]).astype(int)

    return df