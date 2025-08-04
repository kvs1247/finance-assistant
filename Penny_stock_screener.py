
# Penny_stock_screener.py

import os
import yfinance as yf
import pandas as pd
import requests
import time
import nsetools
from Penny_config import *
from Penny_sector_utils import get_sector_from_name, get_sector_robust
from Penny_technical_indicators import calculate_indicators
from Penny_final_recommender import compute_final_score
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()
openai_api_key = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 1. News Fetching (using NewsAPI)
NEWSAPI_KEY = "6c55a81cee6345f0b84832dbf2c0e017"   # Replace with your actual API key

def fetch_news_headlines(company_name, api_key=NEWSAPI_KEY):
    # Fetch 3 most recent headlines
    url = f'https://newsapi.org/v2/everything?q={company_name}&sortBy=publishedAt&pageSize=3&apiKey={api_key}'
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            articles = resp.json().get('articles', [])
            return [a['title'] for a in articles]
        else:
            return []
    except Exception as e:
        print(f"News fetch failed for {company_name}: {e}")
        return []

# 2. 3Y CAGR calculation
def calculate_cagr(old, new, years):
    if old and new and years > 0 and old > 0:
        return (new / old) ** (1 / years) - 1
    return 0.0

def get_penny_stocks(symbols, openai_api_key):
    filtered_stocks = []
    print("Total symbols:", len(symbols))
    print(openai_api_key)

    for symbol in symbols:
        try:
            stock = yf.Ticker(symbol + '.NS')
            info = stock.info
            #print(f"\n--- processing the {symbol} INFO ---")
            #print(info)
            hist = stock.history(period='90d')  # For technical indicators
            sector = info.get('sector')
            price = info.get('currentPrice')
            market_cap = info.get('marketCap')
            pe_ratio = info.get('trailingPE')
            roe = info.get('returnOnEquity', 0) * 100 if info.get('returnOnEquity') else 0
            debt_equity = info.get('debtToEquity')
            volume = info.get('averageVolume10days', 0)
            name = info.get('shortName', symbol)
            print(f"\n------ {symbol} ------")
            print("Name:           ", name)
            print("Sector:         ", sector)
            print("Price:          ", price)
            print("Market Cap:     ", market_cap)
            print("PE Ratio:       ", pe_ratio)
            print("ROE:            ", roe)
            print("Debt/Equity:    ", debt_equity)
            
            print("Avg Volume 10d: ", volume)

            # -- Revenue Growth (1Y) --
            revenue_growth = info.get('revenueGrowth')
            print("Revenue Growth: ", revenue_growth)

            # -- 3Y Revenue CAGR calculation, advanced filtering --
            # yfinance financials: Quarterly by default, pick annual if available
            fin_df = stock.financials.T
            # Look for at least 4 years of revenue
            if 'Total Revenue' in fin_df.columns and len(fin_df) >= 4:
                revenues = fin_df['Total Revenue'].sort_index(ascending=False)
                rev_last = float(revenues.iloc[0])
                rev_3y_ago = float(revenues.iloc[3])
                cagr_3y = calculate_cagr(rev_3y_ago, rev_last, 3)
            else:
                cagr_3y = 0.0

            # -- Robust sector mapping --
            sector_yf = info.get('sector')
            sector = get_sector_robust(sector_yf, name)
            # Apply filters
            if price is None or price > PRICE_LIMIT:
                continue
            if market_cap is None or market_cap < MIN_MARKET_CAP_CR * 1e7:
                continue
            if pe_ratio is None or pe_ratio > MAX_PE_RATIO:
                continue
            if debt_equity is not None and debt_equity > MAX_DEBT_TO_EQUITY:
                continue
            if roe < MIN_ROE:
                continue
            # Either positive YoY or positive 3Y CAGR
            if (revenue_growth is None or revenue_growth <= 0) and (cagr_3y <= 0):
                continue
            if volume < MIN_VOLUME:
                continue
            if sector not in SECTORS_TO_INCLUDE:
                continue

            techs = calculate_indicators(hist)
            if not techs['Bullish']:
                continue
            # Fetch news headlines
            news_headlines = fetch_news_headlines(name)
            print(f"Processing {symbol}: {name}, Price: {price}, Market Cap: {market_cap / 1e7} Cr, Sector: {sector}")
            news_str = ". ".join(news_headlines) if news_headlines else f"{name} recent company news unavailable."

            filtered_stocks.append({
                'Symbol': symbol,
                'Name': name,
                'Price': price,
                'Market Cap (Cr)': market_cap / 1e7,
                'PE Ratio': pe_ratio,
                'ROE (%)': roe,
                'Revenue Growth': revenue_growth,
                '3Y CAGR': cagr_3y,
                'D/E Ratio': debt_equity,
                'Volume': volume,
                'Sector': sector,
                'RSI': techs['RSI'],
                'MACD': techs['MACD_Diff'],
                'SMA20': techs['SMA20'],
                'SMA50': techs['SMA50'],
                'News Sentiment Text': news_str
            })

            # Sleep 0.2s between requests to avoid API throttling
            time.sleep(0.2)

        except Exception as e:
            print(f"Error processing {symbol}: {e}")
            continue

    df = pd.DataFrame(filtered_stocks)
    print("Filtered stocks:", filtered_stocks)
    print("DataFrame columns:", df.columns)
    print("DataFrame len:", len(df))
    #df = df.sort_values(by='Price')
    return df

# ---- Automate for daily/weekly run ----
def main():
    import sys
    
    #openai_api_key = "<YOUR_OPENAI_API_KEY>"  # WARNING: Do not hardcode in prod!
    # Load NSE symbols (replace with your preferred list logic)
    from nsetools import Nse
    nse = Nse()
    symbols = list(nse.get_stock_codes().keys())[1:100]  # Limit for demo/testing

    print("Running penny stock screener...")
    stocks_df = get_penny_stocks(symbols, openai_api_key)
    print("Penny stocks found:", len(stocks_df))

    # Add AI-based recommendation scores
    summary_rows = []
    for i, row in stocks_df.iterrows():
        rec = compute_final_score(row, openai_api_key, news=row['News Sentiment Text'])
        out = row.to_dict()
        out.update(rec)
        summary_rows.append(out)
        # Sleep to prevent OpenAI rate limit
        time.sleep(0.2)

    summary_df = pd.DataFrame(summary_rows)
    date_str = pd.Timestamp.now().strftime('%Y-%m-%d')
    outfile = f"penny_stock_screened_{date_str}.csv"
    summary_df.to_csv(outfile, index=False)
    print(f"\n{len(summary_df)} penny stocks found. Results saved to {outfile}.")
    print(summary_df[['Symbol', 'Name', 'Price', 'Final Score', 'Recommendation', 'Justification']].head())

if __name__ == "__main__":
    main()
