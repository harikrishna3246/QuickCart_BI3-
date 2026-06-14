import pandas as pd

def get_summary_report(df: pd.DataFrame):
    """
    Computes summary metrics and structures qualitative data for reporting:
    - Total feedback rows
    - Sentiment breakdown (counts and percentages)
    - Category breakdown (counts and percentages)
    - Source-wise sentiment analysis (for stacked bar chart)
    - Representative feedback examples per category
    """
    if df.empty:
        return {
            "total_count": 0,
            "sentiment_summary": pd.DataFrame(columns=["sentiment", "count", "percent"]),
            "category_summary": pd.DataFrame(columns=["category", "count", "percent"]),
            "source_sentiment": pd.DataFrame(columns=["source", "sentiment", "count"]),
            "examples": {}
        }
        
    total_count = len(df)
    
    # 1. Sentiment summary: order consistently Positive, Neutral, Negative
    sentiment_order = ["Positive", "Neutral", "Negative"]
    sent_counts = df["sentiment"].value_counts().reindex(sentiment_order, fill_value=0)
    sentiment_df = sent_counts.reset_index()
    sentiment_df.columns = ["sentiment", "count"]
    sentiment_df["percent"] = (sentiment_df["count"] / total_count * 100).round(1)
    
    # 2. Category summary: order by volume
    cat_counts = df["category"].value_counts()
    category_df = cat_counts.reset_index()
    category_df.columns = ["category", "count"]
    category_df["percent"] = (category_df["count"] / total_count * 100).round(1)
    
    # 3. Source-wise sentiment breakdown
    source_sent = df.groupby(["source", "sentiment"]).size().reset_index(name="count")
    
    # 4. Representative feedback examples per category (2-3 messages)
    # We prioritize negative feedback for categories where issues are common, or pick a diverse mix
    categories = ["Delivery", "Billing", "App Bug", "Staff/Support", "Other"]
    examples = {}
    
    for cat in categories:
        cat_df = df[df["category"] == cat]
        if cat_df.empty:
            continue
            
        # Prioritize negative feedback first to highlight "complaints" as requested, then neutral, then positive
        cat_df = cat_df.copy()
        
        # Define a sorting rank: Negative=0, Neutral=1, Positive=2 to get complaints first
        sentiment_rank = {"Negative": 0, "Neutral": 1, "Positive": 2}
        cat_df["rank"] = cat_df["sentiment"].map(lambda s: sentiment_rank.get(s, 3))
        
        # Sort by rank and then by rating (lower ratings first) or text length (longer text usually has more context)
        cat_df = cat_df.sort_values(by=["rank", "rating"], ascending=[True, True])
        
        # Extract top 3 examples
        top_examples = cat_df.head(3)
        examples[cat] = top_examples[["id", "feedback_text", "sentiment", "summary", "rating", "source"]].to_dict(orient="records")
        
    return {
        "total_count": total_count,
        "sentiment_summary": sentiment_df,
        "category_summary": category_df,
        "source_sentiment": source_sent,
        "examples": examples
    }
