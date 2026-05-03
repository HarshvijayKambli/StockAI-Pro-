import yfinance as yf
from nsetools import Nse
import pandas as pd

nse = Nse()

# ---------------- ALL NSE STOCKS ----------------
def get_all_nse_stocks():
    return list(nse.get_stock_codes().keys())[1:]


# ---------------- NIFTY 50 STOCKS ----------------
def get_nifty50_stocks():
    return [
        "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
        "ICICIBANK.NS", "SBIN.NS", "LT.NS", "HINDUNILVR.NS",
        "ITC.NS", "KOTAKBANK.NS", "AXISBANK.NS", "ASIANPAINT.NS",
        "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS", "WIPRO.NS",
        "ULTRACEMCO.NS", "TITAN.NS", "NESTLEIND.NS", "POWERGRID.NS",
        "NTPC.NS", "ONGC.NS", "COALINDIA.NS", "JSWSTEEL.NS",
        "TATASTEEL.NS", "HCLTECH.NS", "TECHM.NS", "DRREDDY.NS",
        "CIPLA.NS", "DIVISLAB.NS", "BRITANNIA.NS", "EICHERMOT.NS",
        "HEROMOTOCO.NS", "BAJAJFINSV.NS", "GRASIM.NS", "ADANIENT.NS",
        "ADANIPORTS.NS", "BPCL.NS", "INDUSINDBK.NS", "APOLLOHOSP.NS",
        "SHREECEM.NS", "UPL.NS", "HDFCLIFE.NS", "SBILIFE.NS",
        "BAJAJ-AUTO.NS", "M&M.NS", "TATAMOTORS.NS", "IOC.NS"
    ]


# ---------------- LOAD STOCK DATA ----------------
def load_stock(symbol, interval="1d", period="60d"):
    try:
        df = yf.download(symbol, interval=interval, period=period)

        # Reset index
        df.reset_index(inplace=True)

        # Fix MultiIndex issue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Lowercase columns
        df.columns = df.columns.str.lower()

        # Fix date column (IMPORTANT)
        if "datetime" in df.columns:
            df.rename(columns={"datetime": "date"}, inplace=True)

        elif "date" not in df.columns:
            raise ValueError("No date column found in stock data")

        # Convert to proper datetime
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date

        # Drop invalid rows
        df = df.dropna(subset=["date"])

        return df

    except Exception as e:
        print(f"❌ Error loading stock {symbol}: {e}")
        return pd.DataFrame()