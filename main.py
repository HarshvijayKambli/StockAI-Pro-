import pandas as pd
import numpy as np

# Core
from src.data_loader import load_stock
from src.sentiment import apply_sentiment, aggregate_sentiment
from src.features import create_stock_features, merge_data
from src.model import train_model
from src.output import generate_output
from src.news_api import get_news   

# Advanced
from src.evaluate import evaluate
from src.decision import get_decision
from src.risk import calculate_risk
from src.backtest import backtest
from src.multi_horizon import multi_horizon_predictions
from src.portfolio import portfolio_recommendation
from src.chatbot import chatbot_response
from src.logger import log
from src.lstm_model import train_lstm, predict_next_price


# ---------------- SINGLE PIPELINE ----------------
def run_pipeline(symbol, interval, period):

    print(f"\n⏳ Running {interval} timeframe for {symbol}...\n")

    try:
        # Load stock data
        stock_df = load_stock(symbol, interval=interval, period=period)

        if stock_df.empty:
            print("❌ No stock data")
            return None

        # ---------------- LIVE NEWS ----------------
        news_df = get_news(symbol)

        if news_df.empty:
            news_df = pd.DataFrame({
                "date": [pd.Timestamp.today()],
                "news": ["No news available"]
            })

        news_df["date"] = pd.to_datetime(news_df["date"], errors="coerce")

        # Sentiment
        news_df = apply_sentiment(news_df)
        sentiment_df = aggregate_sentiment(news_df)

        # Features
        stock_df = create_stock_features(stock_df)

        # Merge
        final_df = merge_data(stock_df, sentiment_df)

        if final_df.empty:
            print("❌ No merged data")
            return None

        # ---------------- ML MODEL ----------------
        model, X_test, preds, probs, acc, features = train_model(final_df, True)

        # ---------------- LSTM ----------------
        lstm_model, scaler, X_lstm = train_lstm(final_df)
        lstm_price = predict_next_price(lstm_model, scaler, X_lstm)

        last_price = final_df["close"].iloc[-1]
        lstm_direction = "UP" if lstm_price > last_price else "DOWN"

        # 🔥 LSTM Confidence
        difference = abs(lstm_price - last_price)
        lstm_confidence = min(100, (difference / last_price) * 100 * 10)

        # Evaluation
        print("\n📊 Evaluation:")
        y_test = final_df["target"].iloc[-len(preds):]
        evaluate(y_test, preds)

        # Output
        generate_output(final_df, model, preds, probs, features, news_df, acc)

        return final_df, preds, probs, acc, lstm_price, lstm_direction, lstm_confidence

    except Exception as e:
        print(f"❌ Error in pipeline: {e}")
        return None


# ---------------- MAIN ----------------
def main():

    print("🚀 MULTIMODAL EXPLAINABLE AI SYSTEM\n")

    symbol = "TCS.NS"

    results = {}

    timeframes = {
        "5m": "7d",
        "15m": "60d",
        "1h": "60d",
        "1d": "60d"
    }

    for tf, period in timeframes.items():
        result = run_pipeline(symbol, tf, period)
        if result:
            results[tf] = result

    if not results:
        print("❌ No results generated")
        return

    # ---------------- HYBRID DECISION ----------------
    print("\n🔥 HYBRID AI DECISION ENGINE\n")

    votes = []

    for tf, (df, preds, probs, acc, lstm_price, lstm_direction, lstm_conf) in results.items():

        ml_pred = "UP" if preds[-1] == 1 else "DOWN"
        ml_conf = max(probs[-1])

        print(f"{tf} → ML: {ml_pred} ({round(ml_conf*100,2)}%) | LSTM: {lstm_direction} ({round(lstm_conf,2)}%)")

        # ✅ Strong hybrid logic
        if ml_pred == lstm_direction and ml_conf > 0.6:
            votes.append(ml_pred)

    # Final decision
    if votes.count("UP") > votes.count("DOWN"):
        final_decision = "BUY"
    elif votes.count("DOWN") > votes.count("UP"):
        final_decision = "SELL"
    else:
        final_decision = "HOLD"

    print(f"\n📢 FINAL HYBRID DECISION: {final_decision}")

    # ---------------- ADVANCED SYSTEM ----------------
    df, preds, probs, acc, lstm_price, lstm_direction, lstm_conf = results.get("1d", list(results.values())[0])

    df = multi_horizon_predictions(df)

    pred = preds[-1]
    confidence = max(probs[-1])

    sentiment = df["sentiment_score"].iloc[-1] if "sentiment_score" in df else 0
    rsi = df["rsi"].iloc[-1] if "rsi" in df else 50

    decision = get_decision(pred, confidence, sentiment, rsi)

    risk = calculate_risk(df)

    strategy_return, market_return = backtest(df, preds)

    print("\n🔥 FINAL AI SYSTEM OUTPUT\n")

    print(f"Prediction: {'UP' if pred == 1 else 'DOWN'}")
    print(f"Confidence: {round(confidence*100,2)}%")
    print(f"LSTM Price: {round(lstm_price,2)}")
    print(f"Decision: {decision}")
    print(f"Risk Level: {risk}")

    print("\n📊 Backtesting:")
    print(f"Strategy Return: {round(strategy_return,2)}%")
    print(f"Market Return: {round(market_return,2)}%")

    print("\n⏳ Multi-Horizon:")
    print(f"1 Day → {df['target_1d'].iloc[-1]}")
    print(f"5 Day → {df['target_5d'].iloc[-1]}")
    print(f"10 Day → {df['target_10d'].iloc[-1]}")

    portfolio_recommendation({
        symbol: {
            "decision": decision,
            "confidence": round(confidence*100, 2)
        }
    })

    chatbot_response(symbol, decision, "AI-based sentiment + technical indicators")

    log("System executed successfully")


if __name__ == "__main__":
    main()