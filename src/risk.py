import numpy as np

def calculate_risk(df):
    volatility = df["returns"].std()

    drawdown = (df["close"].cummax() - df["close"]) / df["close"].cummax()
    max_drawdown = drawdown.max()

    if volatility > 0.03 or max_drawdown > 0.1:
        return "HIGH"
    elif volatility > 0.015:
        return "MEDIUM"
    else:
        return "LOW"