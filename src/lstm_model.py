import numpy as np
 
from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf

Sequential = tf.keras.Sequential
LSTM = tf.keras.layers.LSTM
Dense = tf.keras.layers.Dense

# ---------------- TRAIN MODEL ----------------
def train_lstm(df):

    data = df["close"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    data = scaler.fit_transform(data)

    X, y = [], []

    for i in range(10, len(data)):
        X.append(data[i-10:i])
        y.append(data[i])

    X, y = np.array(X), np.array(y)

    model = Sequential()
    model.add(LSTM(50, return_sequences=False, input_shape=(X.shape[1], 1)))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=5, batch_size=16, verbose=0)

    return model, scaler, X


# ---------------- PREDICT FUNCTION (ADD HERE) ----------------
def predict_next_price(model, scaler, X):

    last_sequence = X[-1].reshape(1, X.shape[1], 1)

    pred = model.predict(last_sequence, verbose=0)

    # Convert back to real price
    pred_price = scaler.inverse_transform(pred)[0][0]

    return pred_price