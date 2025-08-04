
# Penny_final_recommender.py



from Penny_ai_stock_scorer import analyze_sentiment_finbert, gpt_score_stock

def compute_final_score(row, openai_api_key, news=None):
    # Step 1: Run sentiment analysis on real news (or fallback)
    news_txt = news if news else f"{row['Name']} reported strong results and sees business expansion in its core sector."
    sentiment_scores = analyze_sentiment_finbert(news_txt)
    sentiment_score = 100 * sentiment_scores.get('positive', 0) # 0-100 scale

    # Step 2: Run GPT scoring
    gpt_score, reason = gpt_score_stock(row, openai_api_key)

    # Step 3: Combine into final score
    final_score = round((0.6 * gpt_score) + (0.4 * sentiment_score), 2)

    # Step 4: Generate recommendation
    if final_score >= 70:
        recommendation = "✅ Recommend"
    elif final_score >= 50:
        recommendation = "⚠️ Watchlist"
    else:
        recommendation = "❌ Skip"

    return {
        "GPT Score": gpt_score,
        "Sentiment Score": round(sentiment_score, 2),
        "Final Score": final_score,
        "Recommendation": recommendation,
        "Justification": reason
    }
