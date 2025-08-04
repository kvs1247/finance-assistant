import os
import pandas as pd
import yfinance as yf
from openai import OpenAI
import requests
from bs4 import BeautifulSoup
from datetime import datetime
import re
import json

# Initialize OpenAI client
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_company_sector(company_name, stocks_df):
    """Get sector for a company from stocks.csv"""
    try:
        return stocks_df[stocks_df['Company'] == company_name]['Sector'].values[0]
    except:
        # Fallback to yfinance if not in CSV
        try:
            ticker = stocks_df[stocks_df['Company'] == company_name]['Ticker'].values[0]
            stock = yf.Ticker(ticker)
            return stock.info.get('sector', 'Unknown')
        except:
            return 'Unknown'

'''
def fetch_sector_news(sector, max_articles=10):
    """Fetch news for a sector using yfinance"""
    try:
        # Search for sector ETFs as proxy
        # Updated ETF mapping in sector_analyzer.py
        etfs = {
            'Technology': 'XLK',
            'Information Technology': 'XLK',
            'Healthcare': 'XLV',
            'Financial': 'XLF',
            'Banking/Financials': 'XLF',
            'Consumer Cyclical': 'XLY',
            'Consumer Discretionary': 'XLY',
            'Energy': 'XLE',
            'Conglomerate / Energy': 'XLE',
            'Telecommunications': 'IYZ',
            'Consumer Staples': 'XLP',
            'Utilities': 'XLU',
            'Engineering': 'XLI',  # Industrials ETF
            'Cement': 'XLB',       # Materials ETF
            'Automobile': 'CARZ',  # Global Auto ETF
            'Pharmaceuticals': 'XLV',
            'Financial Services': 'XLF'
        }
               
        ticker = etfs.get(sector, 'SPY')  # Default to SPY
        stock = yf.Ticker(ticker)
        news = stock.news[:max_articles]
              
        return [{
            'title': item['title'],
            'publisher': item['publisher'],
            'link': item['link'],
            'date': item.get('providerPublishTime', ''),
            'content': item.get('content', '')[:500]
        } for item in news]
    except Exception as e:       
        # Fallback to sector name search
        return yf.Ticker(sector.replace(" ", "")).news[:max_articles]
  ####
'''
def fetch_sector_news(sector, max_articles=15):
    """Fetch news for a sector using yfinance with expanded ETF mapping and keyword fallback"""
    try:
        # Comprehensive ETF mapping with sector aliases
        etfs = {
            'Technology': 'XLK',
            'Information Technology': 'XLK',
            'Healthcare': 'XLV',
            'Pharmaceuticals': 'XLV',
            'Financial': 'XLF',
            'Banking/Financials': 'XLF',
            'Financial Services': 'XLF',
            'Consumer Cyclical': 'XLY',
            'Consumer Discretionary': 'XLY',
            'Energy': 'XLE',
            'Conglomerate / Energy': 'XLE',
            'Telecommunications': 'IYZ',
            'Consumer Staples': 'XLP',
            'Engineering': 'XLI',
            'Industrials': 'XLI',
            'Cement': 'XLB',
            'Materials': 'XLB',
            'Automobile': 'CARZ',
            'Utilities': 'XLU',
            'Real Estate': 'XLRE'
        }
        
        # Sector normalization with common aliases
        sector_aliases = {
            "Banking": "Financial",
            "Financials": "Financial",
            "Tech": "Technology",
            "IT": "Information Technology",
            "Auto": "Automobile",
            "Pharma": "Pharmaceuticals",
            "Industrial": "Engineering",
            "Building Materials": "Materials"
        }
        
        # Normalize sector name
        normalized_sector = sector_aliases.get(sector, sector)
        
        # Get ETF or use sector name as keyword
        ticker = etfs.get(normalized_sector, None)
        
        if ticker:
            stock = yf.Ticker(ticker)
            news = stock.news[:max_articles]
        else:
            # Fallback to sector keyword search
            news = yf.Ticker(normalized_sector.replace(" ", "")).news[:max_articles]
            return formatted_news(news)
        #return [{
         #   'title': item['title'],
          #  'publisher': item['publisher'],
           # 'link': item['link'],
            #'date': item.get('providerPublishTime', ''),
            #'content': item.get('content', '')[:500]
        #} for item in news]
    
    except Exception as e:
        #print(f"Error fetching sector news: {str(e)}")
        # Final fallback: Use web scraping for sector news
        try:
            return scrape_sector_news(sector, max_articles)
        except Exception as fallback_e:
            print(f"Fallback scraping failed: {str(fallback_e)}")
            return []
        

def formatted_news(news_items):
    """Standardize news format across sources"""
    print("Formatting news ...")
    return [{
        'title': item.get('title', ''),
        'publisher': item.get('publisher', ''),
        'link': item.get('link', ''),
        'date': item.get('providerPublishTime', item.get('date', '')),
        'content': item.get('content', item.get('content', ''))[:500]
    } for item in news_items]


def scrape_sector_news(sector, max_articles=15):
    """Scrape sector-specific news from Moneycontrol as fallback"""
    try:
        # Format sector for URL
        formatted_sector = re.sub(r'\s+', '-', sector.lower())
        url = f"https://www.moneycontrol.com/news/business/{formatted_sector}/"
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        news_items = soup.find_all('li', class_='clearfix', limit=max_articles)
        
        news_articles = []
        
        for item in news_items:
            # Extract title and link
            title_tag = item.find('h2')
            if title_tag and title_tag.a:
                title = title_tag.a.text.strip()
                link = title_tag.a['href']
            else:
                continue
                
            # Extract publisher
            publisher_tag = item.find('span', class_='authorp')
            publisher = publisher_tag.text.strip() if publisher_tag else "Moneycontrol"
            
            # Extract date
            date_tag = item.find('span', class_='list_dt')
            date_str = date_tag.text.strip() if date_tag else ""
            
            # Parse date (format: "Jun 21, 2025")
            if date_str:
                try:
                    date_obj = datetime.strptime(date_str, '%b %d, %Y')
                    date = date_obj.strftime('%Y-%m-%d')
                except ValueError:
                    date = date_str
            else:
                date = ""
                
            # Extract content snippet
            content_tag = item.find('p')
            content = content_tag.text.strip() if content_tag else ""
            
            news_articles.append({
                'title': title,
                'publisher': publisher,
                'link': link,
                'date': date,
                'content': content[:500]  # Truncate long content
            })
            
        return news_articles
        
    except requests.exceptions.RequestException as e:
        print(f"Network error during scraping: {str(e)}")
        return []
    except Exception as e:
        print(f"Scraping error for {sector}: {str(e)}")
        return []


def build_policy_prompt(sector, news_articles):
    """Construct prompt for GPT-4 policy analysis"""
    news_summaries = "\n".join(
        [f"{i+1}. {article['title']} ({article['date']}): {article['content'][:200]}..." 
         for i, article in enumerate(news_articles)]
    )
    
    return f"""
You are a seasoned financial policy analyst and senior portfolio manager. Analyze recent news for the {sector} sector and identify:
1. NEW policy changes/legislation
2. Potential impact on investors (positive/negative/neutral)
3. Overall sector sentiment

Output in JSON format:
{{
  "policy_changes": [
    {{
      "description": "Brief description",
      "impact": "positive/negative/neutral",
      "confidence": 0-1
    }}
  ],
  "overall_sector_sentiment": "positive/negative/neutral",
  "key_insights": "2-3 bullet points"
}}

Recent sector news:
{news_summaries}
"""

def gpt4_policy_analysis(sector, news_articles):
    """Analyze sector news for policy changes using GPT-4"""
    if not news_articles:
        return {"error": "No sector news available"}
    
    prompt = build_policy_prompt(sector, news_articles)
    
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": "You are a financial policy analyst."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        return {"error": str(e)}
