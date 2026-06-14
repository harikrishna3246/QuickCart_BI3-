import pandas as pd
from dateutil.parser import parse
import re

def fix_date(x):
    """
    Standardizes timestamps by parsing mixed string formats using dateutil.parser.
    Returns a datetime object or None if parsing fails.
    """
    if pd.isna(x) or str(x).strip() == "" or str(x).lower() == "nan":
        return None
    try:
        return parse(str(x))
    except Exception:
        return None

def is_meaningful(text):
    """
    Spam filter for feedback text. Returns False for meaningless/short messages.
    """
    if not isinstance(text, str):
        return False
    
    stripped = text.strip()
    
    # Rule: len(text) < 3
    if len(stripped) < 3:
        return False
    
    # Specific spam/test rows
    lower = stripped.lower()
    spam_words = {
        "ok", "good", "nice", "test", "hello", "asdf", "none", "n/a", 
        "na", "null", "no", "okay", "thanks", "thank you", "bye", "hi", 
        "123", "abc", "xyz"
    }
    if lower in spam_words:
        return False
        
    # Check if text is only symbols/digits/spaces
    # e.g., ".", "??", "!!!", "12345"
    if all(ch in " .,!?:;-_@#*&^%$()[]{}1234567890" for ch in stripped):
        return False
        
    return True

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw customer feedback DataFrame:
    1. Standardizes and strips column names.
    2. Fills missing expected columns.
    3. Trims and checks feedback text for nulls and whitespace.
    4. Filters out duplicate texts.
    5. Standardizes mixed date formats.
    6. Filters out short or meaningless spam rows.
    """
    # Create copy to avoid modifying original
    df = df.copy()
    
    # Strip whitespace from column names
    df.columns = [col.strip() for col in df.columns]
    
    # Ensure expected columns are present
    expected_cols = ["id", "timestamp", "source", "rating", "feedback_text"]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = pd.NA

    # Clean rating column: numeric convert
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    
    # Clean source column
    df["source"] = df["source"].astype(str).str.strip()
    
    # Clean feedback text: string convert, strip whitespace, handle NaN
    df["feedback_text"] = df["feedback_text"].astype(str).replace("nan", "", regex=False).str.strip()
    
    # Rule 1 & 2: Remove empty rows
    df = df[df["feedback_text"].notna()]
    df = df[df["feedback_text"] != ""]
    
    # Rule 3: Remove meaningless rows (spam filter)
    df = df[df["feedback_text"].apply(is_meaningful)]
    
    # Rule 4: Deduplicate based on feedback_text
    df = df.drop_duplicates(subset=["feedback_text"], keep="first")
    
    # Rule 5: Standardize timestamps
    df["timestamp"] = df["timestamp"].apply(fix_date)
    
    # Re-order and select target columns
    cleaned_df = df[expected_cols].copy()
    
    # Reset index
    cleaned_df = cleaned_df.reset_index(drop=True)
    
    return cleaned_df
