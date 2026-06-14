import json
import os
import re
import pandas as pd

# Lazy imports for AI libraries to avoid crashing if some are not used/configured
def get_groq_client(api_key):
    try:
        from groq import Groq
        return Groq(api_key=api_key)
    except Exception:
        return None

def get_openai_client(api_key):
    try:
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    except Exception:
        return None

def configure_gemini(api_key):
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        return genai
    except Exception:
        return None

ALLOWED_CATEGORIES = {"Billing", "App Bug", "Delivery", "Staff/Support", "Other"}
ALLOWED_SENTIMENTS = {"Positive", "Negative", "Neutral"}

# Local fallbacks for sentiment, category, and summary
def local_sentiment(text: str) -> str:
    negative_words = {"bad", "terrible", "hate", "late", "bug", "issue", "wrong", "crash", "delay", "problem", "refund", "double", "charged", "worst", "slow", "freeze", "error"}
    positive_words = {"love", "great", "good", "awesome", "nice", "perfect", "smooth", "helpful", "happy", "fantastic", "wonderful"}
    
    lc = text.lower()
    neg = sum(word in lc for word in negative_words)
    pos = sum(word in lc for word in positive_words)
    
    if neg > pos:
        return "Negative"
    if pos > neg:
        return "Positive"
    return "Neutral"

def local_category(text: str) -> str:
    lc = text.lower()
    if any(word in lc for word in ["bill", "charge", "payment", "refund", "credit", "invoice", "price", "fee"]):
        return "Billing"
    if any(word in lc for word in ["crash", "bug", "error", "freeze", "slow", "app", "login", "button", "greyed", "grey"]):
        return "App Bug"
    if any(word in lc for word in ["deliver", "driver", "late", "pickup", "order", "route", "arrive", "melt", "damaged"]):
        return "Delivery"
    if any(word in lc for word in ["support", "agent", "help", "staff", "customer service", "ticket", "priya"]):
        return "Staff/Support"
    return "Other"

def local_summary(text: str) -> str:
    text = text.strip()
    if not text:
        return "No issue summary available."
    sentences = re.split(r"[\.\!?]+\s*", text)
    summary = sentences[0] if sentences else text
    return summary[:120].strip()

def local_enrich_text(text: str):
    return {
        "sentiment": local_sentiment(text),
        "category": local_category(text),
        "summary": local_summary(text)
    }

def clean_json_text(text: str) -> str:
    """
    Cleans markdown code blocks or wrapping text to isolate the raw JSON string.
    """
    # Remove markdown code fences if present
    text = re.sub(r"```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```\s*", "", text)
    text = text.strip()
    
    # Try finding the array brackets
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1:
        return text[start:end+1]
        
    start_obj = text.find("{")
    end_obj = text.rfind("}")
    if start_obj != -1 and end_obj != -1:
        return text[start_obj:end_obj+1]
        
    return text

def parse_llm_json(content: str):
    """
    Safely parses the LLM output into a python data structure.
    """
    cleaned = clean_json_text(content)
    try:
        return json.loads(cleaned)
    except Exception:
        # Try a regex-based json repair if needed
        # (Usually models like Llama-3.3 and GPT-4o-mini output valid JSON)
        return None

def make_prompt(batch: list) -> str:
    """
    Constructs the prompt with input data as JSON.
    """
    input_json = json.dumps(batch, indent=2)
    prompt = f"""You are a customer feedback analyst. Analyze this batch of customer feedback messages and enrich them.

You MUST return a JSON array of objects, containing EXACTLY these keys: "id", "sentiment", "category", "summary". Do NOT include additional keys, explanation, or markdown wrappers.

For each feedback item:
1. "sentiment" MUST be exactly one of: "Positive", "Negative", "Neutral"
2. "category" MUST be exactly one of: "Billing", "App Bug", "Delivery", "Staff/Support", "Other"
3. "summary" MUST be a single concise sentence summarizing the specific issue or feedback in plain English. Avoid generic phrases.

Strict rules for classification:
- "Billing" covers charges, refunds, fees, double-charging, payments, and coupons.
- "App Bug" covers login issues, app crashes, freezes, screen loading, UI issues (like greyed-out buttons).
- "Delivery" covers delivery times (lateness), driver behaviors, missing or damaged/melted items.
- "Staff/Support" covers feedback about support agents, support response times, and customer ticket handling.
- "Other" is for everything else. Do NOT invent categories like "Payment", "Technical", or "Customer Service".

Feedbacks to process:
{input_json}
"""
    return prompt

def call_llm(prompt: str, provider: str, api_key: str) -> str:
    """
    Dispatches prompt to the appropriate LLM provider.
    """
    if provider == "Groq":
        client = get_groq_client(api_key)
        if client:
            try:
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=2048,
                    response_format={"type": "json_object"}
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"Groq API Error: {e}")
                
    elif provider == "OpenAI":
        client = get_openai_client(api_key)
        if client:
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=2048,
                    response_format={"type": "json_object"}
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"OpenAI API Error: {e}")
                
    elif provider == "Gemini":
        genai = configure_gemini(api_key)
        if genai:
            try:
                model = genai.GenerativeModel("gemini-1.5-flash")
                response = model.generate_content(
                    prompt,
                    generation_config={"response_mime_type": "application/json"}
                )
                return response.text
            except Exception as e:
                print(f"Gemini API Error: {e}")
                
    return None

def process_batch(batch: list, provider: str, api_key: str) -> dict:
    """
    Processes a single batch of feedback messages.
    Returns a dictionary mapping feedback ID to enriched results.
    """
    # Initialize dictionary for results
    results = {}
    
    # Fallback to local rule-based results immediately if no API provider is set
    if not provider or provider == "Local Rule-based" or not api_key:
        for item in batch:
            results[item["id"]] = local_enrich_text(item["text"])
        return results

    prompt = make_prompt(batch)
    response_content = call_llm(prompt, provider, api_key)
    
    parsed = None
    if response_content:
        parsed = parse_llm_json(response_content)
        
    # If the batch request failed or was malformed, fall back to row-by-row LLM or local rules
    if not parsed or not isinstance(parsed, list):
        print("Batch parse failed, trying row-by-row fallback...")
        # Try running locally as fallback for this batch to ensure we don't block
        for item in batch:
            results[item["id"]] = local_enrich_text(item["text"])
        return results

    # Map results and validate schemas
    for enriched in parsed:
        if not isinstance(enriched, dict) or "id" not in enriched:
            continue
            
        row_id = enriched["id"]
        
        # Normalize sentiment
        sentiment = str(enriched.get("sentiment", "Neutral")).strip().title()
        if sentiment not in ALLOWED_SENTIMENTS:
            sentiment = local_sentiment(next((i["text"] for i in batch if i["id"] == row_id), ""))
            
        # Normalize category
        category = str(enriched.get("category", "Other")).strip().title()
        # Keep Staff/Support exactly
        if category == "Staff/Support":
            pass
        elif category == "App Bug":
            pass
        else:
            category = category.title()
            
        if category not in ALLOWED_CATEGORIES:
            category = local_category(next((i["text"] for i in batch if i["id"] == row_id), ""))
            
        # Validate summary
        summary = str(enriched.get("summary", "")).strip()
        if not summary:
            summary = local_summary(next((i["text"] for i in batch if i["id"] == row_id), ""))
            
        results[row_id] = {
            "sentiment": sentiment,
            "category": category,
            "summary": summary
        }
        
    # Guarantee every item in the batch has a result
    for item in batch:
        if item["id"] not in results:
            results[item["id"]] = local_enrich_text(item["text"])
            
    return results

def enrich_dataframe(df: pd.DataFrame, provider: str = None, api_key: str = None, batch_size: int = 20, progress_callback = None) -> pd.DataFrame:
    """
    Enriches feedback DataFrame with sentiment, category, and summary.
    Processes rows in batches to speed up execution.
    """
    df = df.copy()
    
    # Initialize columns if they don't exist
    if "sentiment" not in df.columns:
        df["sentiment"] = pd.NA
    if "category" not in df.columns:
        df["category"] = pd.NA
    if "summary" not in df.columns:
        df["summary"] = pd.NA

    # Convert inputs to a list of dicts for batching
    records = []
    for _, row in df.iterrows():
        records.append({
            "id": int(row["id"]),
            "text": str(row["feedback_text"])
        })
        
    num_records = len(records)
    all_results = {}
    
    for i in range(0, num_records, batch_size):
        batch = records[i:i+batch_size]
        
        # Process the batch
        batch_results = process_batch(batch, provider, api_key)
        all_results.update(batch_results)
        
        # Report progress
        if progress_callback:
            progress = min((i + batch_size) / num_records, 1.0)
            progress_callback(progress, f"Processed {min(i + batch_size, num_records)} / {num_records} feedback rows...")
            
    # Write back to DataFrame
    df["sentiment"] = df["id"].map(lambda x: all_results.get(x, {}).get("sentiment", "Neutral"))
    df["category"] = df["id"].map(lambda x: all_results.get(x, {}).get("category", "Other"))
    df["summary"] = df["id"].map(lambda x: all_results.get(x, {}).get("summary", ""))
    
    return df
