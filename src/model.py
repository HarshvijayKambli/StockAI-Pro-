from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import numpy as np


def train_model(df, use_sentiment=True):

    # ---------------- TARGET ----------------
    df["future_return"] = df["close"].pct_change().shift(-1)

    df["target"] = df["future_return"].apply(
        lambda x: 1 if x > 0.002 else 0   # 0.2% threshold
    )

    df = df.dropna()
    features = ['ma_10', 'ma_50', 'rsi', 'macd', 'trend']

    if use_sentiment:
        features.append("sentiment_score")

    # ---------------- DATA ----------------
    X = df[features]
    y = df["target"]

    split = int(len(df) * 0.8)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # ---------------- MODEL ----------------
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        random_state=42
    )

    model.fit(X_train, y_train)

    # ---------------- PREDICTION ----------------
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)

    # ---------------- ACCURACY ----------------
    acc = accuracy_score(y_test, preds)

    return model, X_test, preds, probs, acc, features
