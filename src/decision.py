def get_decision(pred, confidence, sentiment, rsi):

    if pred == 1 and confidence > 0.7:
        if sentiment > 0 and rsi < 70:
            return "BUY"
    
    if pred == 0 and confidence > 0.7:
        return "SELL"
    
    return "HOLD"