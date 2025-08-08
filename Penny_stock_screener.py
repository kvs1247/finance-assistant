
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
'''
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
            if price is None:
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

            # Sleep 0.02s between requests to avoid API throttling
            time.sleep(0.02)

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
# Stock_screener.py (formerly Penny_stock_screener.py)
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

# News Fetching (using NewsAPI)
NEWSAPI_KEY = "YOUR_NEWSAPI_KEY"
'''
def fetch_news_headlines(company_name, api_key=NEWSAPI_KEY):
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
            hist_90d = stock.history(period='90d')
            sector_yf = info.get('sector')
            name = info.get('shortName', symbol)

            price = info.get('currentPrice')
            market_cap = info.get('marketCap')
            pe_ratio = info.get('trailingPE')
            roe = info.get('returnOnEquity', 0) * 100 if info.get('returnOnEquity') else 0
            debt_equity = info.get('debtToEquity')
            volume = info.get('averageVolume10days', 0)
            
            revenue_growth = info.get('revenueGrowth')  # YoY
            fin_df = stock.financials.T if hasattr(stock, 'financials') else pd.DataFrame()
            quarterly = stock.quarterly_financials.T if hasattr(stock, 'quarterly_financials') else pd.DataFrame()
            print("="*50)
            print(f"Processing: {symbol}.NS - {name}")
            print(f"  Sector         : {sector_yf}")
            print(f"  Price          : {price}")
            print(f"  Market Cap     : {market_cap}")
            print(f"  PE Ratio       : {pe_ratio}")
            print(f"  ROE (%)        : {roe}")
            print(f"  Debt/Equity    : {debt_equity}")
            print(f"  Avg Vol (10d)  : {volume}")
            print(f"  Revenue Growth : {revenue_growth}")
            # Print first few rows of financials for inspection
            if not fin_df.empty:
                print("  Annual Financials (first 2 periods):")
                print(fin_df.head(2))
            else:
                print("  Annual Financials: None")

            if not quarterly.empty:
                print("  Quarterly Financials (first 4 periods):")
                print(quarterly.head(4))
            else:
                print("  Quarterly Financials: None")
            print("="*50)
            # Market cap filter (≥ 1000 cr)
            if market_cap is None or market_cap < 1000 * 1e7:
                print (f"\n\n\n Skipping {symbol}: Market Cap < 1000 Cr")
                continue

            # Net sales filter: Positive for last 12 quarters
            #if 'Total Revenue' not in quarterly.columns or len(quarterly) < 12:
                #print(f"\n\n\n Skipping {symbol}: Not enough quarterly data")
                #continue
            #if (quarterly['Total Revenue'].fillna(0) <= 0).any():
                #print(f"\n\n\n Skipping {symbol}: Negative or zero revenue in last 12 quarters")
                #continue

            # Basic financial filters
            if pe_ratio is None or pe_ratio > MAX_PE_RATIO:
                print(f"\n\n\n Skipping {symbol}: PE Ratio > {MAX_PE_RATIO}")
                continue
            if debt_equity is not None and debt_equity > MAX_DEBT_TO_EQUITY:
                print(f"\n\n\n Skipping {symbol}: Debt/Equity > {MAX_DEBT_TO_EQUITY}")
                continue
            if roe < MIN_ROE:
                print(f"\n\n\n Skipping {symbol}: ROE < {MIN_ROE}")
                continue
            if (revenue_growth is None or revenue_growth <= 0):
                print(f"\n\n\n Skipping {symbol}: Revenue Growth <= 0")
                # 3Y CAGR as fallback
                if 'Total Revenue' in fin_df.columns and len(fin_df) >= 4:
                    revenues = fin_df['Total Revenue'].sort_index(ascending=False)
                    rev_last = float(revenues.iloc[0])
                    rev_3y_ago = float(revenues.iloc[3])
                    cagr_3y = calculate_cagr(rev_3y_ago, rev_last, 3)
                    if cagr_3y <= 0:
                        print(f"\n\n\n Skipping {symbol}: 3Y CAGR <= 0")
                        continue
                else:
                    continue
            if volume < MIN_VOLUME:
                print(f"\n\n\n Skipping {symbol}: Volume < {MIN_VOLUME}")
                continue
            sector = get_sector_robust(sector_yf, name)
            #if sector not in SECTORS_TO_INCLUDE:
             #   continue

            techs = calculate_indicators(hist_90d)
            if not techs['Bullish']:
                print(f"\n\n\n Skipping {symbol}: Technical indicators not bullish")
                #continue

            # Net profits last year, last 2 quarters, last quarter
            net_profit_1yr = fin_df['Net Income'].iloc[0] if 'Net Income' in fin_df.columns and len(fin_df) > 0 else None
            net_profit_last_2q = sum(quarterly['Net Income'].iloc[:2]) if 'Net Income' in quarterly.columns and len(quarterly) >= 2 else None
            net_profit_last_q = quarterly['Net Income'].iloc[0] if 'Net Income' in quarterly.columns and len(quarterly) > 0 else None

            # Volumes (shares & value) for different periods
            volume_metrics = {}
            for label, yf_period in [('6mo','6mo'), ('3mo','3mo'), ('1mo','1mo'), ('1wk','1wk'), ('today','1d')]:
                h = stock.history(period=yf_period)
                volume_metrics[f'vol_{label}_shares'] = h['Volume'].sum() if not h.empty else 0
                volume_metrics[f'vol_{label}_amt'] = (h['Volume'] * h['Close']).sum() if not h.empty else 0

            # News headlines
            news_headlines = fetch_news_headlines(name)
            news_str = ". ".join(news_headlines) if news_headlines else f"{name} recent company news unavailable."

            out = {
                'Symbol': symbol,
                'Name': name,
                'Price': price,
                'Market Cap (Cr)': market_cap/1e7 if market_cap else None,
                'PE Ratio': pe_ratio,
                'ROE (%)': roe,
                'Revenue Growth': revenue_growth,
                'D/E Ratio': debt_equity,
                'Volume': volume,
                'Sector': sector,
                'RSI': techs['RSI'],
                'MACD': techs['MACD_Diff'],
                'SMA20': techs['SMA20'],
                'SMA50': techs['SMA50'],
                'News Sentiment Text': news_str,
                'Net Profit (1Y)': net_profit_1yr,
                'Net Profit (2Q)': net_profit_last_2q,
                'Net Profit (1Q)': net_profit_last_q,
            }
            # Extend with volume metrics
            out.update({
                'Volume (6mo)': volume_metrics['vol_6mo_shares'],
                'Volume Value (6mo)': volume_metrics['vol_6mo_amt'],
                'Volume (3mo)': volume_metrics['vol_3mo_shares'],
                'Volume Value (3mo)': volume_metrics['vol_3mo_amt'],
                'Volume (1mo)': volume_metrics['vol_1mo_shares'],
                'Volume Value (1mo)': volume_metrics['vol_1mo_amt'],
                'Volume (1wk)': volume_metrics['vol_1wk_shares'],
                'Volume Value (1wk)': volume_metrics['vol_1wk_amt'],
                'Volume (today)': volume_metrics['vol_today_shares'],
                'Volume Value (today)': volume_metrics['vol_today_amt']
            })
            filtered_stocks.append(out)
            time.sleep(0.2)
        except Exception as e:
            print(f"Error processing {symbol}: {e}")
            continue

    df = pd.DataFrame(filtered_stocks)
    print("Filtered stocks:", filtered_stocks)
    print("DataFrame columns:", df.columns)
    print("DataFrame len:", len(df))
    return df

# ---- Optionally: CLI automation for daily/weekly batch run ----
def main():
    from nsetools import Nse
    nse = Nse()
    # Top 500 NSE symbols
    symbols = list(nse.get_stock_codes().keys())[1:501]
    print("Running stock screener...")
    stocks_df = get_penny_stocks(symbols, openai_api_key)
    print("Stocks found:", len(stocks_df))

    summary_rows = []
    for i, row in stocks_df.iterrows():
        rec = compute_final_score(row, openai_api_key, news=row['News Sentiment Text'])
        out = row.to_dict()
        out.update(rec)
        summary_rows.append(out)
        time.sleep(0.2)
    summary_df = pd.DataFrame(summary_rows)
    date_str = pd.Timestamp.now().strftime('%Y-%m-%d')
    outfile = f"stock_screened_{date_str}.csv"
    summary_df.to_csv(outfile, index=False)
    print(f"\n{len(summary_df)} stocks found. Results saved to {outfile}.")
    print(summary_df[['Symbol', 'Name', 'Price', 'Final Score', 'Recommendation', 'Justification']].head())

if __name__ == "__main__":
    main()
