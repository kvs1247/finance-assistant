'''
import pandas as pd

def compute_sentiment_score(sentiment_df):
    """Calculate sentiment score between 0-1 based on sentiment analysis"""
    if sentiment_df is None or sentiment_df.empty:
        return 0.5  # Neutral if no data
    
    positive_count = (sentiment_df['overall_sentiment'] == 'positive').sum()
    negative_count = (sentiment_df['overall_sentiment'] == 'negative').sum()
    total_news = len(sentiment_df)
    
    # Calculate score: 1.0 (all positive) to 0.0 (all negative)
    return (positive_count - negative_count) / total_news * 0.5 + 0.5

def compute_policy_score(policy_result):
    """Convert policy sentiment to numerical score (0-1)"""
    if not policy_result or 'overall_sector_sentiment' not in policy_result:
        return 0.5  # Neutral
    
    sentiment_map = {
        'positive': 1.0,
        'neutral': 0.5,
        'negative': 0.0
    }
    return sentiment_map.get(policy_result['overall_sector_sentiment'], 0.5)

def compute_document_score(document_context):
    """Placeholder for document-based scoring"""
    return 0.5  # Neutral by default

def compute_overall_score(sentiment_score, policy_score, document_score=None):
    """Calculate weighted overall score"""
    weights = {
        'sentiment': 0.6,
        'policy': 0.4,
        'document': 0.0
    }
    
    if document_score is not None:
        weights = {
            'sentiment': 0.5,
            'policy': 0.3,
            'document': 0.2
        }
    else:
        document_score = 0.0
        
    return (
        (sentiment_score * weights['sentiment']) +
        (policy_score * weights['policy']) +
        (document_score * weights['document'])
    )

def generate_recommendation(overall_score):
    """Generate investment recommendation based on score"""
    if overall_score >= 0.7:
        return "BUY", "🟢 Strong buy signal: positive sentiment and favorable policies"
    elif overall_score <= 0.3:
        return "SELL", "🔴 Sell signal: negative sentiment or regulatory risks"
    else:
        return "HOLD", "🟡 Hold: neutral/mixed outlook"
'''
import pandas as pd

def compute_sentiment_score(sentiment_df):
    """
    Calculate sentiment score in [-1,1] range based on sentiment analysis
    - Negative score: More negative sentiment
    - Positive score: More positive sentiment
    - Zero: Neutral sentiment
    """
    if sentiment_df.empty:
        return 0.0  # Neutral if no data
    
    # Weighted sentiment calculation using confidence
    positive = sentiment_df[sentiment_df['overall_sentiment'] == 'positive']['confidence'].sum()
    negative = sentiment_df[sentiment_df['overall_sentiment'] == 'negative']['confidence'].sum()
    total = len(sentiment_df)
    
    # Calculate score: (positive - negative) / total -> range [-1, 1]
    return (positive - negative) / total

def compute_policy_score(policy_result):
    """
    Convert policy sentiment to numerical score (-1 to 1)
    """
    if not policy_result or 'overall_sector_sentiment' not in policy_result:
        return 0.0  # Neutral
    
    sentiment_map = {
        'positive': 1.0,
        'neutral': 0.0,
        'negative': -1.0
    }
    return sentiment_map.get(policy_result['overall_sector_sentiment'], 0.0)

def generate_recommendation(scaled_score):
    """
    Generate investment recommendation based on score with visual indicators
    - > 0.3: Green BUY recommendation
    - < -0.3: Red SELL recommendation
    - Otherwise: Orange HOLD recommendation
    """
    if scaled_score > 0.3:
        return "BUY", "🟢 Sector performing well - consider increasing investment"
    elif scaled_score < -0.3:
        return "SELL", "🔴 Negative outlook - monitor closely or reduce exposure"
    else:
        return "HOLD", "🟠 Stable conditions - maintain current position"

