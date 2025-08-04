
# Penny_technical_indicators.py

import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import MACD

def calculate_indicators(df):
    # Input: df is a DataFrame from yfinance.history() with a 'Close' column
    # Output: dict of RSI, MACD, SMA20, SMA50, SMA alignment

    df['SMA20'] = df['Close'].rolling(window=20).mean()
    df['SMA50'] = df['Close'].rolling(window=50).mean()

    rsi = RSIIndicator(close=df['Close']).rsi().iloc[-1]
    macd_diff = MACD(close=df['Close']).macd_diff().iloc[-1]
    sma20 = df['SMA20'].iloc[-1]
    sma50 = df['SMA50'].iloc[-1]

    return {
        'RSI': rsi,
        'MACD_Diff': macd_diff,
        'SMA20': sma20,
        'SMA50': sma50,
        'Bullish': sma20 > sma50 and macd_diff > 0
    }
