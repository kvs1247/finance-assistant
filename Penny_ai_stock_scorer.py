
# Penny_ai_stock_scorer.py

import openai
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import torch

# Load FinBERT model for sentiment
MODEL_NAME = "ProsusAI/finbert"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

def analyze_sentiment_finbert(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    scores = softmax(outputs.logits.numpy()[0])
    labels = ["negative", "neutral", "positive"]
    return dict(zip(labels, scores))

def gpt_score_stock(row, openai_api_key):
    openai_client = openai_api_key
    #openai_client = openai.OpenAI(api_key=openai_api_key)

    prompt = f"""
Evaluate the following stock and assign a score (0-100) for its growth potential in the next 12–18 months.
Consider fundamentals, technicals, sector, and sentiment.

- Name: {row['Name']}
- Price: ₹{row['Price']}
- Market Cap: ₹{round(row['Market Cap (Cr)'], 2)} Cr
- PE Ratio: {row['PE Ratio']}
- ROE: {row['ROE (%)']}%
- Revenue Growth: {row['Revenue Growth']}
- D/E Ratio: {row['D/E Ratio']}
- Volume: {row['Volume']}
- Sector: {row['Sector']}
- RSI: {round(row['RSI'], 2)}
- MACD: {round(row['MACD'], 2)}
- SMA20 > SMA50: {row['SMA20'] > row['SMA50']}
- News Sentiment: [Assume recent news sentiment is available separately]

Respond in this format only:
Score: <0–100>
Reason: <1-line justification>
"""

    try:
        '''
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}]
        )'''
        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}]
        )

        content = response.choices[0].message.content.strip()
        if "Score" in content:
            parts = content.split("Reason:")
            score_line = parts[0].strip().replace("Score:", "").strip()
            reason = parts[1].strip() if len(parts) > 1 else "N/A"
            score = int(score_line)
        else:
            score, reason = 0, "Invalid response"
    except Exception as e:
        score, reason = 0, f"Error: {e}"

    return score, reason
