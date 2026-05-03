import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Modules
from src.data_loader import load_stock, get_nifty50_stocks
from src.features import create_stock_features, merge_data
from src.sentiment import apply_sentiment, aggregate_sentiment
from src.model import train_model
from src.portfolio_optimizer import portfolio_optimizer
from src.news_api import get_news
from src.lstm_model import train_lstm, predict_next_price

# ============== PAGE CONFIG ==============
st.set_page_config(
    page_title="StockAI Pro | Intelligent Market Predictions",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============== CUSTOM CSS ==============
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp { font-family: 'Inter', sans-serif; }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        padding-top: 2rem;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stButton button { color: #ffffff; }
    [data-testid="stSidebar"] .stSelectbox > div > div {
        background-color: #0f3460;
        border: 1px solid #e94560;
        border-radius: 10px;
        color: white;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        color: white; font-size: 2.2rem; font-weight: 700; margin: 0;
        display: flex; align-items: center; gap: 15px;
    }
    .main-header p {
        color: rgba(255,255,255,0.85); font-size: 1rem;
        margin-top: 0.5rem; margin-bottom: 0;
    }

    .metric-container {
        display: grid; grid-template-columns: repeat(4, 1fr);
        gap: 1.5rem; margin-bottom: 2rem;
    }
    .metric-card {
        background: white; border-radius: 16px; padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08); border: 1px solid #f0f0f0;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .metric-card:hover { transform: translateY(-5px); box-shadow: 0 8px 30px rgba(0,0,0,0.12); }
    .metric-card .label {
        font-size: 0.85rem; color: #6b7280; font-weight: 500;
        text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.5rem;
    }
    .metric-card .value { font-size: 1.8rem; font-weight: 700; color: #1f2937; }
    .metric-card .subtext { font-size: 0.8rem; color: #9ca3af; margin-top: 0.3rem; }
    .metric-card.up .value { color: #10b981; }
    .metric-card.down .value { color: #ef4444; }
    .metric-card.neutral .value { color: #6366f1; }

    .section-header {
        display: flex; align-items: center; gap: 12px;
        margin: 2rem 0 1rem 0; padding-bottom: 0.75rem;
        border-bottom: 2px solid #f3f4f6;
    }
    .section-header h2 { font-size: 1.3rem; font-weight: 600; color: #1f2937; margin: 0; }
    .section-header .icon { font-size: 1.5rem; }

    .prediction-grid {
        display: grid; grid-template-columns: repeat(2, 1fr);
        gap: 1.5rem; margin-bottom: 2rem;
    }
    .prediction-card {
        background: white; border-radius: 16px; padding: 1.75rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08); border: 1px solid #f0f0f0;
    }
    .prediction-card h3 {
        font-size: 1.1rem; font-weight: 600; color: #374151;
        margin-bottom: 1.25rem; display: flex; align-items: center; gap: 10px;
    }
    .prediction-stats { display: grid; grid-template-columns: repeat(2, 1fr); gap: 1rem; }
    .stat-item {
        text-align: center; padding: 1rem;
        background: #f9fafb; border-radius: 12px;
    }
    .stat-item .stat-label {
        font-size: 0.75rem; color: #6b7280;
        text-transform: uppercase; letter-spacing: 0.5px;
    }
    .stat-item .stat-value { font-size: 1.5rem; font-weight: 700; margin-top: 0.3rem; }
    .stat-value.up { color: #10b981; }
    .stat-value.down { color: #ef4444; }

    .decision-banner {
        padding: 1.5rem 2rem; border-radius: 16px; margin: 1.5rem 0;
        display: flex; align-items: center; justify-content: space-between;
    }
    .decision-banner.buy { background: linear-gradient(135deg, #10b981 0%, #059669 100%); }
    .decision-banner.sell { background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); }
    .decision-banner.hold { background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); }
    .decision-banner h3 { color: white; font-size: 1.3rem; font-weight: 600; margin: 0; }
    .decision-banner .badge {
        background: rgba(255,255,255,0.2); color: white;
        padding: 0.5rem 1.5rem; border-radius: 50px;
        font-weight: 600; font-size: 1.1rem;
    }

    .news-card {
        background: white; border-radius: 12px; padding: 1.25rem 1.5rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.06);
        border-left: 4px solid #e5e7eb;
        transition: all 0.3s ease; margin-bottom: 0.75rem;
    }
    .news-card:hover { box-shadow: 0 4px 20px rgba(0,0,0,0.1); }
    .news-card.positive { border-left-color: #10b981; }
    .news-card.negative { border-left-color: #ef4444; }
    .news-card .news-title {
        font-size: 0.95rem; color: #1f2937;
        font-weight: 500; line-height: 1.5;
    }
    .news-card .sentiment-badge {
        display: inline-block; padding: 0.25rem 0.75rem;
        border-radius: 50px; font-size: 0.75rem;
        font-weight: 600; margin-top: 0.75rem;
    }
    .sentiment-badge.positive { background: #d1fae5; color: #059669; }
    .sentiment-badge.negative { background: #fee2e2; color: #dc2626; }

    .portfolio-card {
        background: white; border-radius: 16px; padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    }
    .allocation-bar {
        height: 12px; background: #f3f4f6;
        border-radius: 6px; overflow: hidden; margin: 1rem 0;
    }
    .allocation-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 6px; transition: width 0.5s ease;
    }

    .indicator-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
    .indicator-item { background: #f9fafb; border-radius: 12px; padding: 1.25rem; text-align: center; }
    .indicator-item .ind-label { font-size: 0.8rem; color: #6b7280; font-weight: 500; }
    .indicator-item .ind-value { font-size: 1.4rem; font-weight: 700; color: #1f2937; margin-top: 0.3rem; }

    .welcome-container {
        text-align: center; padding: 4rem 2rem; background: white;
        border-radius: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    }
    .welcome-container h2 { font-size: 1.8rem; color: #1f2937; margin-bottom: 1rem; }
    .welcome-container p {
        color: #6b7280; font-size: 1.1rem;
        max-width: 500px; margin: 0 auto 2rem auto;
    }

    .sidebar-header {
        color: white; font-size: 1.5rem; font-weight: 700;
        margin-bottom: 2rem; padding: 0 1rem;
        display: flex; align-items: center; gap: 10px;
    }
    .sidebar-section { margin-bottom: 1.5rem; padding: 0 0.5rem; }
    .sidebar-label {
        color: #94a3b8; font-size: 0.75rem; text-transform: uppercase;
        letter-spacing: 1px; margin-bottom: 0.5rem; font-weight: 600;
    }

    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #e94560 0%, #ff6b6b 100%);
        color: white; border: none; padding: 0.875rem 1.5rem;
        border-radius: 12px; font-weight: 600; font-size: 1rem;
        cursor: pointer; transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(233, 69, 96, 0.4);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(233, 69, 96, 0.5);
    }

    .confidence-meter {
        width: 100%; height: 8px; background: #e5e7eb;
        border-radius: 4px; overflow: hidden; margin-top: 0.5rem;
    }
    .confidence-fill { height: 100%; border-radius: 4px; transition: width 0.5s ease; }
    .confidence-fill.high { background: linear-gradient(90deg, #10b981, #059669); }
    .confidence-fill.medium { background: linear-gradient(90deg, #f59e0b, #d97706); }
    .confidence-fill.low { background: linear-gradient(90deg, #ef4444, #dc2626); }
</style>
""", unsafe_allow_html=True)

# ============== SIDEBAR ==============
with st.sidebar:
    st.markdown('<div class="sidebar-header">📊 StockAI Pro</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">Select Stock</div>', unsafe_allow_html=True)
    stocks = get_nifty50_stocks()
    stock = st.selectbox("", stocks, label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">Timeframe</div>', unsafe_allow_html=True)
    timeframe = st.selectbox("", ["5m", "15m", "1h", "1d"], label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    period = "7d" if timeframe == "5m" else "60d"

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🚀 Run Prediction")

    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="color: #64748b; font-size: 0.75rem; text-align: center; padding: 1rem 0; border-top: 1px solid #1e3a5f; margin-top: 2rem;">
        Powered by AI & Machine Learning<br>
        <span style="color: #475569;">v2.0.0</span>
    </div>
    """, unsafe_allow_html=True)

# ============== MAIN CONTENT ==============
st.markdown("""
<div class="main-header">
    <h1>📈 Intelligent Stock Prediction System</h1>
    <p>AI-powered market analysis with LSTM neural networks and sentiment analysis</p>
</div>
""", unsafe_allow_html=True)

if run_btn:
    try:
        with st.spinner(""):
            progress_bar = st.progress(0)
            status_text = st.empty()

            status_text.text("📊 Loading market data...")
            progress_bar.progress(20)
            stock_df = load_stock(stock, interval=timeframe, period=period)
            if stock_df.empty:
                st.error("❌ No stock data found")
                st.stop()

            status_text.text("📰 Fetching latest news...")
            progress_bar.progress(40)
            news_df = get_news(stock)
            if news_df.empty:
                news_df = pd.DataFrame({
                    "date": [pd.Timestamp.today()],
                    "news": ["No news available"]
                })
            news_df["date"] = pd.to_datetime(news_df["date"], errors="coerce")

            status_text.text("🧠 Analyzing sentiment...")
            progress_bar.progress(60)
            news_df = apply_sentiment(news_df)
            sentiment_df = aggregate_sentiment(news_df)

            stock_df = create_stock_features(stock_df)

            final_df = merge_data(stock_df, sentiment_df)
            if final_df.empty:
                st.error("❌ Merge failed")
                st.stop()

            status_text.text("🤖 Training ML models...")
            progress_bar.progress(80)
            model, X_test, preds, probs, acc, features = train_model(final_df, True)

            lstm_model, scaler, X_lstm = train_lstm(final_df)
            lstm_price = predict_next_price(lstm_model, scaler, X_lstm)

            current_price = final_df["close"].iloc[-1]
            lstm_direction = "UP" if lstm_price > current_price else "DOWN"

            difference = abs(lstm_price - current_price)
            lstm_confidence = min(100, (difference / current_price) * 100 * 10)

            pred = preds[-1]
            confidence = max(probs[-1]) * 100
            prediction = "UP" if pred == 1 else "DOWN"

            if prediction == lstm_direction and confidence > 70:
                decision = "BUY" if prediction == "UP" else "SELL"
            else:
                decision = "HOLD"

            progress_bar.progress(100)
            status_text.empty()
            progress_bar.empty()

        # ============== METRICS ROW ==============
        st.markdown(f"""
        <div class="metric-container">
            <div class="metric-card {'up' if prediction == 'UP' else 'down'}">
                <div class="label">ML Prediction</div>
                <div class="value">{'📈' if prediction == 'UP' else '📉'} {prediction}</div>
                <div class="subtext">Random Forest Model</div>
            </div>
            <div class="metric-card neutral">
                <div class="label">ML Confidence</div>
                <div class="value">{confidence:.1f}%</div>
                <div class="confidence-meter">
                    <div class="confidence-fill {'high' if confidence > 70 else 'medium' if confidence > 50 else 'low'}"
                         style="width: {confidence}%"></div>
                </div>
            </div>
            <div class="metric-card neutral">
                <div class="label">Model Accuracy</div>
                <div class="value">{acc*100:.1f}%</div>
                <div class="subtext">Historical Performance</div>
            </div>
            <div class="metric-card">
                <div class="label">Current Price</div>
                <div class="value">&#8377;{current_price:,.2f}</div>
                <div class="subtext">{stock}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ============== PREDICTION CARDS ==============
        st.markdown("""
        <div class="section-header">
            <span class="icon">🤖</span>
            <h2>AI Predictions</h2>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="prediction-grid">
            <div class="prediction-card">
                <h3>🧠 Machine Learning Model</h3>
                <div class="prediction-stats">
                    <div class="stat-item">
                        <div class="stat-label">Direction</div>
                        <div class="stat-value {'up' if prediction == 'UP' else 'down'}">{prediction}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">Confidence</div>
                        <div class="stat-value">{confidence:.1f}%</div>
                    </div>
                </div>
            </div>
            <div class="prediction-card">
                <h3>🔮 LSTM Neural Network</h3>
                <div class="prediction-stats">
                    <div class="stat-item">
                        <div class="stat-label">Predicted Price</div>
                        <div class="stat-value">&#8377;{lstm_price:,.2f}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">Direction</div>
                        <div class="stat-value {'up' if lstm_direction == 'UP' else 'down'}">{lstm_direction}</div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ============== DECISION BANNER ==============
        decision_class = decision.lower()
        decision_emoji = "🟢" if decision == "BUY" else "🔴" if decision == "SELL" else "🟡"

        st.markdown(f"""
        <div class="decision-banner {decision_class}">
            <h3>{decision_emoji} AI Recommendation</h3>
            <div class="badge">{decision}</div>
        </div>
        """, unsafe_allow_html=True)

        # ============== CHARTS ==============
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class="section-header">
                <span class="icon">📉</span>
                <h2>Price Chart</h2>
            </div>
            """, unsafe_allow_html=True)

            fig = go.Figure(data=[go.Candlestick(
                x=final_df["date"],
                open=final_df["open"],
                high=final_df["high"],
                low=final_df["low"],
                close=final_df["close"],
                increasing_line_color='#10b981',
                decreasing_line_color='#ef4444'
            )])
            fig.update_layout(
                template="plotly_white", height=400,
                margin=dict(l=0, r=0, t=10, b=0),
                xaxis_rangeslider_visible=False,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='#f3f4f6')
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("""
            <div class="section-header">
                <span class="icon">🔮</span>
                <h2>LSTM Forecast</h2>
            </div>
            """, unsafe_allow_html=True)

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=final_df["date"], y=final_df["close"],
                name="Actual Price", line=dict(color='#6366f1', width=2)
            ))
            fig2.add_trace(go.Scatter(
                x=[final_df["date"].iloc[-1]], y=[lstm_price],
                mode="markers", name="Predicted",
                marker=dict(size=15, color='#ef4444', symbol='star')
            ))
            fig2.update_layout(
                template="plotly_white", height=400,
                margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='#f3f4f6')
            )
            st.plotly_chart(fig2, use_container_width=True)

        # ============== TECHNICAL INDICATORS & PORTFOLIO ==============
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class="section-header">
                <span class="icon">📊</span>
                <h2>Technical Indicators</h2>
            </div>
            """, unsafe_allow_html=True)

            rsi = final_df["rsi"].iloc[-1]
            sentiment = final_df["sentiment_score"].iloc[-1]
            rsi_status = "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral"
            sentiment_status = "Bullish" if sentiment > 0.1 else "Bearish" if sentiment < -0.1 else "Neutral"

            st.markdown(f"""
            <div class="prediction-card">
                <div class="indicator-grid">
                    <div class="indicator-item">
                        <div class="ind-label">RSI (14)</div>
                        <div class="ind-value">{rsi:.1f}</div>
                        <div style="font-size:0.75rem;color:{'#ef4444' if rsi > 70 else '#10b981' if rsi < 30 else '#6b7280'};">{rsi_status}</div>
                    </div>
                    <div class="indicator-item">
                        <div class="ind-label">Sentiment</div>
                        <div class="ind-value">{sentiment:.2f}</div>
                        <div style="font-size:0.75rem;color:{'#10b981' if sentiment > 0.1 else '#ef4444' if sentiment < -0.1 else '#6b7280'};">{sentiment_status}</div>
                    </div>
                    <div class="indicator-item">
                        <div class="ind-label">Volatility</div>
                        <div class="ind-value">{((final_df['high'] - final_df['low']).mean() / final_df['close'].mean() * 100):.2f}%</div>
                        <div style="font-size:0.75rem;color:#6b7280;">Avg Range</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="section-header">
                <span class="icon">💼</span>
                <h2>Portfolio Allocation</h2>
            </div>
            """, unsafe_allow_html=True)

            allocation = portfolio_optimizer({stock: {"confidence": confidence}})
            for s, w in allocation.items():
                st.markdown(f"""
                <div class="portfolio-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span style="font-weight:600;color:#1f2937;">{s}</span>
                        <span style="font-size:1.5rem;font-weight:700;color:#6366f1;">{w}%</span>
                    </div>
                    <div class="allocation-bar">
                        <div class="allocation-fill" style="width:{w}%"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # ============== NEWS SECTION ==============
        st.markdown("""
        <div class="section-header">
            <span class="icon">📰</span>
            <h2>Latest News &amp; Sentiment</h2>
        </div>
        """, unsafe_allow_html=True)

        for _, row in news_df.tail(5).iterrows():
            sentiment_class = "positive" if row["sentiment_score"] > 0 else "negative"
            sentiment_label = "Positive" if row["sentiment_score"] > 0 else "Negative"
            st.markdown(f"""
            <div class="news-card {sentiment_class}">
                <div class="news-title">{row['news']}</div>
                <span class="sentiment-badge {sentiment_class}">{sentiment_label} ({row['sentiment_score']:.2f})</span>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"❌ An error occurred: {str(e)}")
        st.info("Please try again or select a different stock.")

else:
    # ============== WELCOME STATE ==============
    st.markdown("""
    <div class="welcome-container">
        <div style="font-size: 4rem; margin-bottom: 1rem;">🚀</div>
        <h2>Welcome to StockAI Pro</h2>
        <p>Select a stock from the sidebar and click "Run Prediction" to get AI-powered market
        analysis with LSTM neural networks and sentiment analysis.</p>
        <div style="display: flex; justify-content: center; gap: 2rem; margin-top: 2rem;">
            <div style="text-align: center;">
                <div style="font-size: 2rem;">🤖</div>
                <div style="font-size: 0.9rem; color: #6b7280; margin-top: 0.5rem;">ML Models</div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 2rem;">🧠</div>
                <div style="font-size: 0.9rem; color: #6b7280; margin-top: 0.5rem;">LSTM Networks</div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 2rem;">📰</div>
                <div style="font-size: 0.9rem; color: #6b7280; margin-top: 0.5rem;">News Sentiment</div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 2rem;">📊</div>
                <div style="font-size: 0.9rem; color: #6b7280; margin-top: 0.5rem;">Technical Analysis</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)