# QuickCart Insights Hub: Customer Feedback System

QuickCart is a food and grocery delivery application. Every day it receives thousands of customer messages from support tickets, app store reviews, and survey comments.

This system is a production-ready customer feedback ingestion, cleaning, enrichment, and visualization platform. It processes messy customer feedback datasets in batches using advanced LLMs (Groq Llama-3.3 / OpenAI GPT-4o-mini / Gemini-1.5-flash), stores structured records in an SQLite database, and presents analytical summaries via an interactive 4-page Streamlit Dashboard.

---

## Folder Structure

The project has been refactored into a clean, modular structure:
```
Customer_Feedback_System/
├── app.py                     # Streamlit dashboard app and pipeline execution logic
├── data/
│   └── customer_feedback_raw.csv  # Raw input dataset (~1,800 rows)
├── output/
│   ├── cleaned_feedback.csv   # Cleaned rows (deduplicated, spam-filtered)
│   └── enriched_feedback.csv  # Cleaned and LLM-enriched output CSV
├── database/
│   └── feedback.db            # SQLite database with feedback_analysis table
├── utils/
│   ├── cleaner.py             # Data cleaning, timestamp parsing, and spam filter
│   ├── ai_processor.py        # LLM batch processor (Groq, OpenAI, Gemini, Local)
│   ├── database.py            # SQLAlchemy SQLite connection and loading/saving
│   └── reporting.py           # Metric calculation and representative examples extraction
├── README.md                  # System documentation
└── AI_USAGE_LOG.md            # AI Tools & engineering diary log
```

---

## Setup & Running Guide

### 1. Prerequisites
Ensure you have the Python Launcher (`py`) installed on Windows (Python 3.10+ recommended).

### 2. Install Dependencies
Install all required libraries globally or inside your virtual environment:
```bash
py -m pip install pandas streamlit plotly sqlalchemy python-dateutil openpyxl groq google-generativeai
```

### 3. Set Up API Keys (Optional but Recommended)
Set your API keys as environment variables or supply them directly within the Streamlit sidebar text inputs:
```bash
# Windows Command Prompt
setx GROQ_API_KEY "your-groq-api-key"
setx OPENAI_API_KEY "your-openai-api-key"

# Windows PowerShell
[System.Environment]::SetEnvironmentVariable('GROQ_API_KEY', 'your-groq-api-key', 'User')
[System.Environment]::SetEnvironmentVariable('OPENAI_API_KEY', 'your-openai-api-key', 'User')
```
*Note: Restart your terminal/editor after running these commands to load them.*

### 4. Start the Dashboard
Run the following command in the project root:
```bash
streamlit run app.py
```
This will launch the Streamlit frontend in your default browser (typically at `http://localhost:8501`).

---

## Data Cleaning Assumptions & Handling of "Hidden Traps"

1. **Trap 1: Duplicate Feedbacks with Different IDs**
   * *Assumption*: Customers sometimes resubmit identical feedback messages, or the logging system creates duplicate entries with different IDs.
   * *Resolution*: Standardized on dropping duplicates strictly based on the `feedback_text` column, retaining the first occurrence.
2. **Trap 2: Rating-Sentiment Mismatches (Sarcasm/User Errors)**
   * *Assumption*: Customer star-ratings (1-5★) do not always align with their text. E.g., a customer leaves a 5-star rating but writes: *"Charged twice, terrible app."*
   * *Resolution*: We rely on the AI-determined sentiment classification based on text content, bypassing the raw rating column for sentiment metrics. We also expose a "Hidden Traps Analysis" table in Page 3 of the dashboard showing all mismatched entries.
3. **Trap 3: Blank/Corrupt Timestamps**
   * *Assumption*: Feedback timestamps might be blank or corrupted.
   * *Resolution*: Parsed using the flexible `dateutil.parser` format parser. If a timestamp cannot be resolved, it is safely stored as `None` (`NaT` in pandas) and stored as a NULL column in SQLite.
4. **Trap 4: Spam & Low-Value Rows**
   * *Assumption*: Rows containing single characters, simple greetings, or test codes (e.g. `"ok"`, `"nice"`, `"test"`, `"asdf"`, `"."`, `"?"`) bloat metrics.
   * *Resolution*: Created a filter that excludes rows with length < 3, containing exclusively symbols/numbers, or matching a custom set of low-value strings case-insensitively.
5. **Trap 5: Mixed Timestamp Formats**
   * *Assumption*: Incoming reviews mix styles like `02-Feb-24`, `2024-03-25 16:31:48`, or `March 18, 2024`.
   * *Resolution*: Standardized parsing handles these automatically, and SQLAlchemy writes them to SQLite as ISO-formatted DATETIME values.

---

## Limitations

* **API Rate Limits**: Running 1800 rows through an LLM can trigger rate limits on public free-tier API keys.
* **Context Window in Batches**: A batch size of 20 sends 20 reviews at once. If the text sizes are extremely long, it might exhaust tokens (though average customer reviews are brief).
* **SQLite Single-User Nature**: SQLite is designed for lightweight/local databases. It is not suitable for concurrent write operations in large multi-user systems.

---

## Future Improvements

1. **API Rate Limit Recovery**: Add exponential backoff and retry decorators (using `tenacity` or custom loops) to handle rate limit errors gracefully.
2. **Sentiment Confidence Score**: Modify the AI prompt to return a confidence score (0.0 to 1.0) for sentiment and classification to identify boundary cases.
3. **Time-Series Analysis**: In Page 1, incorporate time-series plots showing category sentiment changes week-over-week or month-over-month.
4. **Active Database Migration**: Transition from SQLite to PostgreSQL or MySQL for scalability and remote server support.
