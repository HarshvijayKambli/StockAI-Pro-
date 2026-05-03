import numpy as np

def generate_output(df, model, preds, probs, features, news_df, acc):

    last_idx = -1

    prediction = "UP" if preds[last_idx] == 1 else "DOWN"
    confidence = round(np.max(probs[last_idx]) * 100, 2)

    # Feature importance
    importances = model.feature_importances_

    feature_contrib = sorted(
        zip(features, importances),
        key=lambda x: x[1],
        reverse=True
    )

    last_date = df["date"].iloc[-1]
    news_today = news_df[news_df["date"] == last_date]

    print("\n" + "="*60)
    print("📈 Stock: TCS")
    print(f"📅 Date: {last_date}")

    print(f"\n🔮 Prediction: {prediction}")
    print(f"📊 Confidence: {confidence}%")

    print("\n🧠 Explanation (Why?):")
    for feat, val in feature_contrib[:3]:
        sign = "+" if val > 0 else "-"
        print(f"{sign} {feat} → {round(val,2)}")

    print("\n📰 News Summary:")

    if len(news_today) == 0:
        print("No news available")
    else:
        for i, row in enumerate(news_today.head(3).itertuples(), 1):
            sentiment = "Positive" if row.sentiment_score > 0 else "Negative"
            print(f"{i}. \"{row.news}\" → {sentiment}")

    print("\n📊 Model Performance:")
    print(f"Accuracy: {round(acc*100,2)}%")

    print("="*60)