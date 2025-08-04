import os
import pandas as pd
import yfinance as yf
from openai import OpenAI
import requests
from bs4 import BeautifulSoup
from datetime import datetime
import re
import json
import time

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

def fetch_sector_news(sector, max_articles=15):
    """Enhanced fetch with comprehensive debugging and multiple fallback methods"""
    print(f"🔍 Starting news fetch for sector: {sector}")
    
    # Comprehensive ETF mapping
    etfs = {
        'Technology': 'XLK', 'Information Technology': 'XLK',
        'Healthcare': 'XLV', 'Pharmaceuticals': 'XLV',
        'Financial': 'XLF', 'Banking/Financials': 'XLF',
        'Financial Services': 'XLF', 'Consumer Cyclical': 'XLY',
        'Consumer Discretionary': 'XLY', 'Energy': 'XLE',
        'Conglomerate / Energy': 'XLE', 'Telecommunications': 'IYZ',
        'Consumer Staples': 'XLP', 'Engineering': 'XLI',
        'Industrials': 'XLI', 'Cement': 'XLB', 'Materials': 'XLB',
        'Automobile': 'CARZ', 'Utilities': 'XLU', 'Real Estate': 'XLRE'
    }
    
    # Sector normalization with common aliases
    sector_aliases = {
        "Banking": "Financial", "Financials": "Financial",
        "Tech": "Technology", "IT": "Information Technology",
        "Auto": "Automobile", "Pharma": "Pharmaceuticals",
        "Industrial": "Engineering", "Building Materials": "Materials"
    }
    
    normalized_sector = sector_aliases.get(sector, sector)
    ticker = etfs.get(normalized_sector, None)
    
    print(f"📊 Normalized sector: {normalized_sector}")
    print(f"🎯 ETF ticker: {ticker}")
    
    # Method 1: yfinance ETF news
    try:
        if ticker:
            print(f"🔄 Trying yfinance with ETF: {ticker}")
            stock = yf.Ticker(ticker)
            news = stock.news[:max_articles]
            print(f"📰 yfinance ETF returned {len(news)} articles")
            
            if news:
                formatted = formatted_news(news)
                print(f"✅ Successfully formatted {len(formatted)} articles from ETF")
                return formatted
            else:
                print("⚠️ yfinance ETF returned empty news list")
        else:
            print("⚠️ No ETF mapping found for sector")
            
    except Exception as e:
        print(f"❌ yfinance ETF method failed: {str(e)}")
    
    # Method 2: yfinance sector keyword
    try:
        print(f"🔄 Trying yfinance with sector keyword: {normalized_sector}")
        keyword_ticker = normalized_sector.replace(" ", "")
        stock = yf.Ticker(keyword_ticker)
        news = stock.news[:max_articles]
        print(f"📰 Keyword search returned {len(news)} articles")
        
        if news:
            formatted = formatted_news(news)
            print(f"✅ Keyword method successful: {len(formatted)} articles")
            return formatted
            
    except Exception as e:
        print(f"❌ yfinance keyword method failed: {str(e)}")
    
    # Method 3: Indian financial news scraping
    try:
        print(f"🔄 Trying Indian financial news for: {sector}")
        indian_news = fetch_indian_sector_news(sector, max_articles)
        print(f"🇮🇳 Indian news returned {len(indian_news)} articles")
        
        if indian_news:
            print(f"✅ Indian news successful: {len(indian_news)} articles")
            return indian_news
            
    except Exception as e:
        print(f"❌ Indian news scraping failed: {str(e)}")
    
    # Method 4: Moneycontrol scraping fallback
    try:
        print(f"🔄 Trying Moneycontrol scraping for: {sector}")
        scraped = scrape_sector_news(sector, max_articles)
        print(f"🕷️ Moneycontrol returned {len(scraped)} articles")
        
        if scraped:
            print(f"✅ Moneycontrol scraping successful: {len(scraped)} articles")
            return scraped
            
    except Exception as e:
        print(f"❌ Moneycontrol scraping failed: {str(e)}")
    
    # Method 5: General market news fallback
    try:
        print("🔄 Trying general market news as last resort")
        spy = yf.Ticker("SPY")
        news = spy.news[:max_articles]
        
        if news:
            formatted = formatted_news(news)
            print(f"🆘 Using general market news: {len(formatted)} articles")
            return formatted
            
    except Exception as e:
        print(f"❌ Even general market news failed: {str(e)}")
    
    print("💥 All methods failed - returning empty list")
    return []

def formatted_news(news_items):
    """Robust news formatting handling nested yfinance structures"""
    print(f"🔧 Formatting {len(news_items)} news items...")
    
    if not news_items:
        print("⚠️ No news items to format")
        return []
    
    formatted = []
    
    for i, item in enumerate(news_items):
        try:
            # Handle nested yfinance structure
            content_dict = item.get('content', {})
            is_nested = isinstance(content_dict, dict)
            
            # Extract title
            title = (
                content_dict.get('title') 
                or item.get('title') 
                or item.get('headline') 
                or 'No Title'
            )
            
            # Extract publisher
            publisher = (
                (content_dict.get('provider') or {}).get('displayName')
                or item.get('publisher')
                or (item.get('source') or {}).get('name')
                or 'Unknown'
            )
            
            # Extract link
            link = (
                (content_dict.get('canonicalUrl') or {}).get('url')
                or item.get('link')
                or item.get('url')
                or ''
            )
            
            # Extract date
            date_value = (
                content_dict.get('pubDate')
                or content_dict.get('displayTime')
                or item.get('providerPublishTime')
                or item.get('publishedAt')
                or item.get('date')
            )
            
            # Format date
            if isinstance(date_value, (int, float)):
                date = datetime.fromtimestamp(date_value).strftime('%Y-%m-%d')
            elif date_value:
                date = str(date_value)[:10]  # Truncate to YYYY-MM-DD
            else:
                date = datetime.now().strftime('%Y-%m-%d')
            
            # Extract content
            content = (
                content_dict.get('summary')
                or content_dict.get('description')
                or item.get('content')
                or item.get('description')
                or item.get('summary')
                or title[:200]  # Fallback to title snippet
            )[:500]  # Truncate to 500 chars
            
            # Build formatted item
            formatted_item = {
                'title': title,
                'publisher': publisher,
                'link': link,
                'date': date,
                'content': content
            }
            formatted.append(formatted_item)
            
        except Exception as e:
            print(f"⚠️ Error formatting item {i}: {str(e)}")
            continue
    
    print(f"✅ Successfully formatted {len(formatted)} articles")
    return formatted

def fetch_indian_sector_news(sector, max_articles=15):
    """Fetch news from Indian financial sites"""
    try:
        # Economic Times sector-specific URLs
        sector_urls = {
            'Banking/Financials': 'https://economictimes.indiatimes.com/industry/banking/finance',
            'Information Technology': 'https://economictimes.indiatimes.com/tech',
            'Pharmaceuticals': 'https://economictimes.indiatimes.com/industry/healthcare/biotech/pharmaceuticals',
            'Automobile': 'https://economictimes.indiatimes.com/industry/auto',
            'Energy': 'https://economictimes.indiatimes.com/industry/energy',
            'Utilities': 'https://economictimes.indiatimes.com/industry/energy/power',
            'Consumer Staples': 'https://economictimes.indiatimes.com/industry/cons-products',
            'Consumer Discretionary': 'https://economictimes.indiatimes.com/industry/cons-products',
            'Telecommunications': 'https://economictimes.indiatimes.com/industry/telecom',
            'Engineering': 'https://economictimes.indiatimes.com/industry/indl-goods/svs',
            'Cement': 'https://economictimes.indiatimes.com/industry/indl-goods/svs/construction'
        }
        
        url = sector_urls.get(sector, 'https://economictimes.indiatimes.com/markets')
        print(f"🔗 Fetching from Economic Times: {url}")
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Try multiple selectors for ET articles
        selectors = [
            'div.eachStory',
            'div[data-articleid]',
            'article',
            'div.story-box'
        ]
        
        articles = []
        for selector in selectors:
            articles = soup.select(selector)[:max_articles]
            if articles:
                break
        
        news_list = []
        for article in articles:
            try:
                # Extract title and link
                title_tag = article.find('h3') or article.find('h2') or article.find('h4')
                if title_tag:
                    link_tag = title_tag.find('a') or title_tag
                    if link_tag:
                        title = link_tag.get_text(strip=True)
                        link = link_tag.get('href', '')
                        
                        if link and not link.startswith('http'):
                            link = 'https://economictimes.indiatimes.com' + link
                        
                        if title:
                            news_list.append({
                                'title': title,
                                'publisher': 'Economic Times',
                                'link': link,
                                'date': datetime.now().strftime('%Y-%m-%d'),
                                'content': title[:200]  # Use title as content snippet
                            })
            except Exception as e:
                continue
        
        print(f"✅ Economic Times: Found {len(news_list)} articles")
        return news_list
        
    except Exception as e:
        print(f"❌ Economic Times failed: {str(e)}")
        return []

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
        
        # Try multiple selectors for Moneycontrol
        selectors = [
            'li.clearfix',
            'div.news_area',
            'article',
            'div.FL.news_dt_txt'
        ]
        
        news_items = []
        for selector in selectors:
            news_items = soup.select(selector)[:max_articles]
            if news_items:
                break
        
        news_articles = []
        
        for item in news_items:
            try:
                # Extract title and link
                title_tag = item.find('h2') or item.find('h3') or item.find('a')
                if title_tag:
                    if title_tag.name == 'a':
                        title = title_tag.get_text(strip=True)
                        link = title_tag.get('href', '')
                    else:
                        link_tag = title_tag.find('a')
                        if link_tag:
                            title = link_tag.get_text(strip=True)
                            link = link_tag.get('href', '')
                        else:
                            continue
                    
                    if not link.startswith('http'):
                        link = 'https://www.moneycontrol.com' + link
                    
                    # Extract publisher
                    publisher_tag = item.find('span', class_='authorp')
                    publisher = publisher_tag.get_text(strip=True) if publisher_tag else "Moneycontrol"
                    
                    # Extract date
                    date_tag = item.find('span', class_='list_dt')
                    date_str = date_tag.get_text(strip=True) if date_tag else ""
                    
                    # Parse date (format: "Jun 21, 2025")
                    if date_str:
                        try:
                            date_obj = datetime.strptime(date_str, '%b %d, %Y')
                            date = date_obj.strftime('%Y-%m-%d')
                        except ValueError:
                            date = date_str
                    else:
                        date = datetime.now().strftime('%Y-%m-%d')
                    
                    # Extract content snippet
                    content_tag = item.find('p')
                    content = content_tag.get_text(strip=True) if content_tag else title[:200]
                    
                    if title:
                        news_articles.append({
                            'title': title,
                            'publisher': publisher,
                            'link': link,
                            'date': date,
                            'content': content[:500]  # Truncate long content
                        })
            except Exception as e:
                continue
                
        return news_articles
        
    except requests.exceptions.RequestException as e:
        print(f"Network error during scraping: {str(e)}")
        return []
    except Exception as e:
        print(f"Scraping error for {sector}: {str(e)}")
        return []

def build_policy_prompt(sector, news_articles):
    """Construct prompt for GPT-4 policy analysis"""
    if not news_articles:
        return None
        
    news_summaries = "\n".join(
        [f"{i+1}. {article['title']} ({article['date']}): {article['content'][:200]}..."
         for i, article in enumerate(news_articles)]
    )
    
    return f"""
You are a seasoned financial policy analyst and senior portfolio manager. Analyze recent news for the {sector} sector and identify:

1. NEW policy changes/legislation
2. Potential impact on investors (positive/negative/neutral)
3. Overall sector sentiment
Output MUST be valid JSON with EXACT structure:
    {{
      "policy_changes": [{{"description": "text", "impact": "positive/negative/neutral", "confidence": 0-1}}],
      "overall_sector_sentiment": "positive/negative/neutral",
      "key_insights": "text"
    }}
    
    Recent sector news:
    {news_summaries}
    """

def gpt4_policy_analysis(sector, news_articles):
    """Analyze sector news for policy changes using GPT-4 with strict output validation"""
    print(f"🤖 Starting PESTEL analysis for {sector}")
    print(f"📊 Analyzing {len(news_articles)} news articles")
    
    # Default response structure
    default_result = {
        "policy_changes": [],
        "overall_sector_sentiment": "neutral",
        "key_insights": "Analysis unavailable"
    }

    if not news_articles:
        print("❌ No news articles provided for analysis")
        return default_result

    prompt = build_policy_prompt(sector, news_articles)
    if not prompt:
        print("❌ Failed to build analysis prompt")
        return default_result

    try:
        print("🔄 Sending request to OpenAI GPT-4...")
        response = openai_client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a financial policy analyst. ALWAYS output valid JSON matching this schema:\n"
                        "{\n"
                        "  \"policy_changes\": [{\"description\": \"text\", \"impact\": \"positive/negative/neutral\", \"confidence\": 0-1}],\n"
                        "  \"overall_sector_sentiment\": \"positive/negative/neutral\",\n"
                        "  \"key_insights\": \"text\"\n"
                        "}\n"
                        "Example:\n"
                        "{\"policy_changes\": [{\"description\": \"New carbon tax\", \"impact\": \"negative\", \"confidence\": 0.8}], "
                        "\"overall_sector_sentiment\": \"negative\", \"key_insights\": \"Increased regulatory risks\"}"
                    )
                },
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.1  # Lower temperature for consistent formatting
        )
        
        result_json = response.choices[0].message.content.strip()
        print(f"✅ Received response: {result_json}")
        
        try:
            result = json.loads(result_json)
            
            # Validate output structure
            if "overall_sector_sentiment" not in result:
                raise KeyError("Missing 'overall_sector_sentiment' key")
                
            # Normalize sentiment values
            sentiment = result["overall_sector_sentiment"].lower()
            if sentiment not in ["positive", "negative", "neutral"]:
                result["overall_sector_sentiment"] = "neutral"
            
            return result
            
        except (json.JSONDecodeError, KeyError) as e:
            print(f"❌ Output format error: {str(e)}")
            print(f"⚠️ Response content: {result_json}")
            return default_result
            
    except Exception as e:
        print(f"❌ API error: {str(e)}")
        return default_result

# Test function for debugging
def test_news_fetch(sector):
    """Test function to debug news fetching"""
    print(f"🧪 Testing news fetch for: {sector}")
    news = fetch_sector_news(sector, max_articles=5)
    print(f"📊 Result: {len(news)} articles found")
    
    if news:
        print("📰 Sample articles:")
        for i, article in enumerate(news[:3]):
            print(f"  {i+1}. {article['title'][:50]}...")
    else:
        print("❌ No articles found")
    
    return news

# Debug function to inspect news structure
def debug_news_structure(news_items, max_items=2):
    """Inspect news item structure for debugging"""
    print("🔍 News structure debug:")
    for i, item in enumerate(news_items[:max_items]):
        print(f"\n--- Item {i} ---")
        print(f"Type: {type(item)}")
        print(f"Keys: {list(item.keys())}")
        
        if 'content' in item:
            print(f"Content type: {type(item['content'])}")
            if isinstance(item['content'], dict):
                print("Nested content keys:", list(item['content'].keys()))
