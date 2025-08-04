# sentiment_analyzer.py
import yfinance as yf
import pandas as pd
from transformers import pipeline
from datetime import datetime
import os
import hashlib
import json

# Initialize FinBERT sentiment classifier
finbert = pipeline("text-classification",
                   model="ProsusAI/finbert",
                   return_all_scores=True)

def fetch_company_news(ticker: str, max_articles: int = 15) -> list:
    """Fetches latest news for a company using yfinance"""
    try:
        stock = yf.Ticker(ticker)
        news = stock.news[:max_articles]
        return [{
            'title': item['title'],
            'publisher': item['publisher'],
            'link': item['link'],
            'date': datetime.fromtimestamp(item['providerPublishTime']).strftime('%Y-%m-%d'),
            'content': item.get('content', '')[:500]  # Truncate long content
        } for item in news]
    except Exception as e:
        print(f"Error fetching news for {ticker}: {e}")
        return []

def analyze_sentiment(articles: list) -> pd.DataFrame:
    """Analyzes sentiment of news articles using FinBERT"""
    results = []
    for article in articles:
        # Analyze both title and content
        title_sentiment = finbert(article['title'])[0]
        content_sentiment = finbert(article['content'])[0] if article['content'] else None
        
        # Determine overall sentiment
        sentiment_scores = {
            'positive': 0,
            'negative': 0,
            'neutral': 0
        }
        
        # Aggregate scores
        for sentiment in title_sentiment:
            sentiment_scores[sentiment['label']] += sentiment['score'] * 0.6  # Title weight
        
        if content_sentiment:
            for sentiment in content_sentiment:
                sentiment_scores[sentiment['label']] += sentiment['score'] * 0.4  # Content weight
        
        # Determine final sentiment with explicit neutral threshold
        max_score = max(sentiment_scores.values())
        final_sentiment = max(sentiment_scores, key=sentiment_scores.get)
        
        # Enhanced neutral classification
        if (sentiment_scores['positive'] - sentiment_scores['negative']) < 0.2:
            final_sentiment = 'neutral'
            confidence = sentiment_scores['neutral']
        else:
            confidence = sentiment_scores[final_sentiment]
        
        results.append({
            'title': article['title'],
            'publisher': article['publisher'],
            'date': article['date'],
            'link': article['link'],
            'overall_sentiment': final_sentiment,
            'confidence': confidence
        })
    
    return pd.DataFrame(results)

def save_sentiment_data(ticker: str, df: pd.DataFrame):
    """Saves sentiment data for future comparison"""
    os.makedirs('data/sentiment', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"data/sentiment/{ticker}_sentiment_{timestamp}.csv"
    df.to_csv(filename, index=False)

def load_last_sentiment(ticker: str):
    """Loads last saved sentiment data"""
    try:
        files = [f for f in os.listdir('data/sentiment') if f.startswith(ticker)]
        if not files:
            return None
        
        # Find latest file using timestamp
        latest_file = max(files, key=lambda x: x.split('_')[-1].split('.')[0])
        return pd.read_csv(f"data/sentiment/{latest_file}")
    except Exception as e:
        print(f"Error loading sentiment data: {e}")
        return None

# --- Data Versioning System (Optional) ---
DATA_VERSION_DIR = "data/versioning"

def get_data_hash(data):
    """Generate SHA-256 hash for data versioning"""
    if isinstance(data, pd.DataFrame):
        data_str = data.to_json()
    elif isinstance(data, dict):
        data_str = json.dumps(data, sort_keys=True)
    else:
        data_str = str(data)
    return hashlib.sha256(data_str.encode()).hexdigest()

def save_data_version(company, data_type, data):
    """Save current data version with timestamp and hash"""
    os.makedirs(f"{DATA_VERSION_DIR}/{company}", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_hash = get_data_hash(data)
    version_file = f"{DATA_VERSION_DIR}/{company}/{data_type}_{timestamp}.json"
    
    if isinstance(data, pd.DataFrame):
        data.to_json(version_file)
    else:
        with open(version_file, 'w') as f:
            json.dump(data, f)
    
    with open(f"{DATA_VERSION_DIR}/{company}/latest_{data_type}.txt", 'w') as f:
        f.write(f"{timestamp}|{data_hash}")
    return data_hash

def load_last_version(company, data_type):
    """Load last saved data version with hash verification"""
    try:
        with open(f"{DATA_VERSION_DIR}/{company}/latest_{data_type}.txt", 'r') as f:
            timestamp, last_hash = f.read().split('|')
        
        version_file = f"{DATA_VERSION_DIR}/{company}/{data_type}_{timestamp}.json"
        if data_type == "sentiment":
            data = pd.read_json(version_file)
        else:
            with open(version_file, 'r') as f:
                data = json.load(f)
        
        current_hash = get_data_hash(data)
        if current_hash != last_hash:
            raise ValueError("Data hash mismatch - possible corruption")
        return data, timestamp
    except (FileNotFoundError, ValueError):
        return None, None

# --- Removed duplicate save_sentiment_data function ---
