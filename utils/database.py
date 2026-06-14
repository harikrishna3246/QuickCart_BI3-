import os
import pandas as pd
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()

class FeedbackAnalysis(Base):
    __tablename__ = 'feedback_analysis'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, nullable=True)
    source = Column(String, nullable=False)
    rating = Column(Float, nullable=True)
    feedback_text = Column(String, nullable=False)
    sentiment = Column(String, nullable=False)
    category = Column(String, nullable=False)
    summary = Column(String, nullable=False)

def get_db_path():
    """
    Returns the absolute path to the database file.
    Creates the parent database directory if it doesn't exist.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_dir = os.path.join(base_dir, "database")
    os.makedirs(db_dir, exist_ok=True)
    return os.path.join(db_dir, "feedback.db")

def get_engine():
    db_path = get_db_path()
    return create_engine(f"sqlite:///{db_path}")

def init_db():
    """
    Initializes the database and creates all tables if they do not exist.
    """
    engine = get_engine()
    Base.metadata.create_all(engine)

def save_feedback(df: pd.DataFrame, append: bool = False):
    """
    Saves a Pandas DataFrame of cleaned + enriched customer feedback to the database.
    
    Parameters:
    - df: The DataFrame to save
    - append: If True, appends to the table. If False, replaces the table (default).
    """
    init_db()
    engine = get_engine()
    
    # Standardize columns to match table schema before exporting
    expected_cols = ["id", "timestamp", "source", "rating", "feedback_text", "sentiment", "category", "summary"]
    df_to_save = df[expected_cols].copy()
    
    # SQLite requires timezone-naive datetime or string formats, cleaner.py produces naive timestamps
    if not df_to_save.empty and pd.api.types.is_datetime64_any_dtype(df_to_save["timestamp"]):
        df_to_save["timestamp"] = df_to_save["timestamp"].dt.to_pydatetime()
        
    mode = "append" if append else "replace"
    
    df_to_save.to_sql(
        FeedbackAnalysis.__tablename__,
        con=engine,
        if_exists=mode,
        index=False
    )

def load_feedback() -> pd.DataFrame:
    """
    Loads all feedback records from the database as a Pandas DataFrame.
    """
    init_db()
    engine = get_engine()
    try:
        df = pd.read_sql_table(FeedbackAnalysis.__tablename__, con=engine)
        # Convert timestamp to datetime if not already
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    except ValueError:
        # Table doesn't exist yet, return empty DataFrame with columns
        return pd.DataFrame(columns=["id", "timestamp", "source", "rating", "feedback_text", "sentiment", "category", "summary"])
