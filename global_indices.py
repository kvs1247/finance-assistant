# global_indices.py
'''
import yfinance as yf
import pandas as pd
from openai import OpenAI

# --- Index Mapping ---
index_map = {
    "Nifty 50": "^NSEI",
    "BSE Sensex": "^BSESN",
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC"
}

# --- Sector & Name Mapping for Indian Indices ---
def load_sector_map(stocks_csv="stocks.csv"):
    """Load sector and company name mapping from stocks.csv."""
    try:
        stocks_df = pd.read_csv(stocks_csv)
        sector_map = dict(zip(stocks_df["Ticker"], stocks_df["Sector"]))
        name_map = dict(zip(stocks_df["Ticker"], stocks_df["Company"]))
        return sector_map, name_map
    except Exception as e:
        print(f"Error loading sector map: {e}")
        return {}, {}

# --- Fetch Constituents ---
def get_constituents(index, stocks_csv="stocks.csv"):
    """Return list of tickers for the given index."""
    if index == "Nifty 50":
        stocks_df = pd.read_csv(stocks_csv)
        return stocks_df["Ticker"].tolist()
    elif index == "BSE Sensex":
        # TODO: Add Sensex tickers or fetch from a data source
        return []
    elif index == "S&P 500":
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        sp500 = pd.read_html(url)[0]
        return sp500["Symbol"].tolist()
    elif index == "NASDAQ":
        # TODO: Add NASDAQ-100 tickers or fetch from a data source
        return []
    return []
# When fetching data for Indian stocks
def add_suffix_if_indian(ticker, index):
    if index in ["Nifty 50", "BSE Sensex"]:
        return ticker + ".NS"
    return ticker
# --- Fetch Movers and Sectors ---
def fetch_movers_and_sectors(tickers, sector_map, name_map, selected_index):
    """Fetch price changes, sector info, and generate movers/sector summary DataFrames."""
    data = []
    for ticker in tickers:
        yf_ticker = add_suffix_if_indian(ticker, selected_index)
        stock = yf.Ticker(yf_ticker)
        try:
            #stock = yf.Ticker(ticker)
            hist = stock.history(period="7d")
            if hist.empty or len(hist) < 2:
                continue
            pct_change = ((hist["Close"][-1] - hist["Close"][-2]) / hist["Close"][-2]) * 100
            name = name_map.get(ticker, ticker)
            sector = sector_map.get(ticker, stock.info.get("sector", "Unknown"))
            data.append({
                "Ticker": ticker,
                "Name": name,
                "% Change": pct_change,
                "Sector": sector
            })
        except Exception:
            continue
    movers = pd.DataFrame(data)
    if movers.empty:
        return movers, pd.DataFrame(), pd.DataFrame()
    gainers = movers.sort_values("% Change", ascending=False).head(10)
    losers = movers.sort_values("% Change", ascending=True).head(10)
    sector_summary = (
        movers.groupby("Sector")["% Change"]
        .mean()
        .reset_index()
        .rename(columns={"% Change": "Avg % Change"})
        .sort_values("Avg % Change", ascending=False)
    )
    return gainers, losers, sector_summary

# --- AI Insight Generation ---
def generate_insight(
    top_gainers, top_losers, sector_summary, portfolio_sectors=None, openai_api_key=None
):
    """Generate a one-line insight using OpenAI GPT-3.5/4."""
    if openai_api_key is None:
        raise ValueError("OpenAI API key must be provided.")
    openai_client = OpenAI(api_key=openai_api_key)
    context = (
        f"Top gainers: {top_gainers[['Ticker','% Change','Sector']].to_dict('records')}\n"
        f"Top losers: {top_losers[['Ticker','% Change','Sector']].to_dict('records')}\n"
        f"Sector summary: {sector_summary.to_dict('records')}\n"
    )
    prompt = f"Context: {context}\n"
    if portfolio_sectors:
        prompt += f"Portfolio sector exposure: {', '.join(portfolio_sectors)}\n"
    prompt += (
        "Generate a one-line insight on how global market movement may impact this portfolio."
    )
    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a financial analyst."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content.strip()

# --- Fetch Index Chart Data ---
def fetch_index_chart(ticker, days=5):
    """Fetch last N days' closing prices for the given index ticker."""
    hist = yf.Ticker(ticker).history(period=f"{days+2}d")
    return hist["Close"].tail(days)

# --- Example Usage in Streamlit ---
# from global_indices import (
#     index_map, load_sector_map, get_constituents,
#     fetch_movers_and_sectors, generate_insight, fetch_index_chart
# )
'''
# global_indices.py

import yfinance as yf
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
import os
load_dotenv()
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
openai_api_key= OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# --- Index Mapping ---
index_map = {
    "Nifty 50": "^NSEI",
    "BSE Sensex": "^BSESN",
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC"
}

def add_suffix_if_indian(ticker, index):
    if index == "Nifty 50":
        return ticker + ".NS"
    if index == "BSE Sensex":
        return ticker + ".BO"
    return ticker

def load_sector_map(stocks_csv="stocks.csv"):
    try:
        stocks_df = pd.read_csv(stocks_csv)
        sector_map = dict(zip(stocks_df["Ticker"], stocks_df["Sector"]))
        name_map = dict(zip(stocks_df["Ticker"], stocks_df["Company"]))
        return sector_map, name_map
    except Exception:
        return {}, {}

def get_constituents(index):
    if index == "Nifty 50":
        url = "https://en.wikipedia.org/wiki/NIFTY_50"
        tables = pd.read_html(url)
        nifty = tables[1]  # Table 1 is usually the list
        return nifty["Symbol"].tolist()
    elif index == "BSE Sensex":
        url = "https://en.wikipedia.org/wiki/BSE_SENSEX"
        tables = pd.read_html(url)
        sensex = tables[1]  # Table 1 is usually the list
        return sensex["Symbol"].tolist()
    elif index == "S&P 500":
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        sp500 = pd.read_html(url)[0]
        return sp500["Symbol"].tolist()
    elif index == "NASDAQ":
        url = "https://en.wikipedia.org/wiki/NASDAQ-100"
        nasdaq = pd.read_html(url)[4]  # Table 4 is usually the list
        return nasdaq["Ticker"].tolist()
    return []

def fetch_movers_and_sectors(tickers, sector_map, name_map, selected_index):
    data = []
    for ticker in tickers:
        yf_ticker = add_suffix_if_indian(ticker, selected_index)
        try:
            stock = yf.Ticker(yf_ticker)
            hist = stock.history(period="7d")
            if hist.empty or len(hist) < 2:
                continue
            pct_change = ((hist["Close"].iloc[-1] - hist["Close"].iloc[-2]) / hist["Close"].iloc[-2]) * 100
            name = name_map.get(ticker, ticker)
            sector = sector_map.get(ticker, stock.info.get("sector", "Unknown"))
            data.append({
                "Ticker": ticker,
                "Name": name,
                "% Change": pct_change,
                "Sector": sector
            })
        except Exception:
            continue
    movers = pd.DataFrame(data)
    if movers.empty:
        return movers, pd.DataFrame(), pd.DataFrame()
    gainers = movers.sort_values("% Change", ascending=False).head(10)
    losers = movers.sort_values("% Change", ascending=True).head(10)
    sector_summary = (
        movers.groupby("Sector")["% Change"]
        .mean()
        .reset_index()
        .rename(columns={"% Change": "Avg % Change"})
        .sort_values("Avg % Change", ascending=False)
    )
    return gainers, losers, sector_summary

def generate_insight(
    top_gainers, top_losers, sector_summary, portfolio_sectors=None, openai_api_key=None
):
    if openai_api_key is None:
        raise ValueError("OpenAI API key must be provided.")
    #openai_client = OpenAI(api_key=openai_api_key)
    context = (
        f"Top gainers: {top_gainers[['Ticker','% Change','Sector']].to_dict('records')}\n"
        f"Top losers: {top_losers[['Ticker','% Change','Sector']].to_dict('records')}\n"
        f"Sector summary: {sector_summary.to_dict('records')}\n"
    )
    prompt = f"Context: {context}\n"
    if portfolio_sectors:
        prompt += f"Portfolio sector exposure: {', '.join(portfolio_sectors)}\n"
    prompt += (
        "Generate a one-line insight on how global market movement may impact this portfolio."
    )
    '''
    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a financial analyst."},
            {"role": "user", "content": prompt}
        ]
    )
    '''
    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a financial analyst."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content.strip()

def fetch_index_chart(ticker, days=5):
    hist = yf.Ticker(ticker).history(period=f"{days+2}d")
    return hist["Close"].tail(days)
