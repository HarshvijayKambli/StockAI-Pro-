def backtest(df, preds):

    capital = 100000
    position = 0

    for i in range(len(preds)):
        price = df["close"].iloc[i]

        if preds[i] == 1 and position == 0:
            position = capital / price
            capital = 0

        elif preds[i] == 0 and position > 0:
            capital = position * price
            position = 0

    final_value = capital + position * df["close"].iloc[-1]

    market_return = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
    strategy_return = (final_value / 100000 - 1) * 100

    return strategy_return, market_return