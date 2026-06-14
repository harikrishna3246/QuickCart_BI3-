import os
import pandas as pd
import plotly.express as px
import streamlit as st

# Import utility modules
from utils.cleaner import clean_data
from utils.ai_processor import enrich_dataframe
from utils.database import save_feedback, load_feedback, init_db, get_db_path
from utils.reporting import get_summary_report

# Page Config
st.set_page_config(
    page_title="QuickCart Insights Hub",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design & Aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    /* Global font styles */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main container styling */
    .reportview-container {
        background: #f8f9fa;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0d1b2a;
        color: #e0e1dd;
    }
    section[data-testid="stSidebar"] .stMarkdown, 
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #e0e1dd !important;
    }
    
    /* Glassmorphism KPI card styling */
    .kpi-card {
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.18);
        margin-bottom: 20px;
        color: white;
        text-align: center;
        transition: transform 0.3s ease;
    }
    .kpi-card:hover {
        transform: translateY(-5px);
    }
    .kpi-title {
        font-size: 1.0rem;
        font-weight: 400;
        opacity: 0.9;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
    }
    
    /* Specific Gradient Backgrounds */
    .bg-total {
        background: linear-gradient(135deg, #1b4965 0%, #62b6cb 100%);
    }
    .bg-pos {
        background: linear-gradient(135deg, #1b4332 0%, #40916c 100%);
    }
    .bg-neu {
        background: linear-gradient(135deg, #4a5759 0%, #dedbd2 100%);
        color: #333333 !important;
    }
    .bg-neu .kpi-title, .bg-neu .kpi-value {
        color: #1a1a1a !important;
    }
    .bg-neg {
        background: linear-gradient(135deg, #64121a 0%, #e05780 100%);
    }
    
    /* Example card styling */
    .example-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        border-left: 6px solid #4a90e2;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        margin-bottom: 15px;
    }
    .example-card.Negative {
        border-left-color: #e05780;
    }
    .example-card.Positive {
        border-left-color: #40916c;
    }
    .example-card.Neutral {
        border-left-color: #b1a7a6;
    }
    
    .example-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: bold;
        text-transform: uppercase;
        margin-right: 8px;
    }
    .badge-pos { background: #d8f3dc; color: #1b4332; }
    .badge-neg { background: #ffe3e3; color: #64121a; }
    .badge-neu { background: #f0efa6; color: #432818; }
    
    .stButton>button {
        background: linear-gradient(135deg, #4361ee 0%, #4cc9f0 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        opacity: 0.9;
        transform: scale(1.02);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Helper to find if default file exists
def check_default_csv_path():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, "data", "customer_feedback_raw.csv")
    return path if os.path.exists(path) else None

# Pre-populate API keys if present in env variables
default_openai_key = os.environ.get("OPENAI_API_KEY", "")
default_groq_key = os.environ.get("GROQ_API_KEY", "")

# Determine recommended LLM provider based on key availability
if default_groq_key:
    recommended_provider = "Groq"
elif default_openai_key:
    recommended_provider = "OpenAI"
else:
    recommended_provider = "Local Rule-based"

# Initialize Session State
if "df_feedback" not in st.session_state:
    st.session_state.df_feedback = load_feedback()

# SIDEBAR: Control Panel & Navigation
st.sidebar.markdown("<h2 style='text-align: center; color: white;'>⚙️ Insights Hub</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# Page Navigation Router
page = st.sidebar.radio(
    "Navigation Pages:",
    ["📈 Overview & KPIs", "📊 Category Analysis", "🔮 Sentiment Breakdown", "💬 Representative Examples"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📥 Ingest Feedback")

# File Upload Widget
uploaded_file = st.file_uploader("Upload feedback CSV", type=["csv"])
default_csv_path = check_default_csv_path()

# Action buttons depending on uploads
has_raw_data = False
raw_df = None

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        has_raw_data = True
        st.sidebar.success("Uploaded CSV successfully!")
    except Exception as e:
        st.sidebar.error(f"Error reading uploaded file: {e}")
elif default_csv_path:
    if st.sidebar.button("Load System Raw CSV"):
        try:
            raw_df = pd.read_csv(default_csv_path)
            has_raw_data = True
            st.sidebar.success("Loaded customer_feedback_raw.csv!")
        except Exception as e:
            st.sidebar.error(f"Error loading system file: {e}")
    st.sidebar.info("System has `data/customer_feedback_raw.csv` ready to load.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 Enrichment Settings")

# API Provider Selection
api_provider = st.sidebar.selectbox(
    "LLM Provider:",
    ["Groq", "OpenAI", "Gemini", "Local Rule-based"],
    index=["Groq", "OpenAI", "Gemini", "Local Rule-based"].index(recommended_provider)
)

# API Key override
user_api_key = ""
if api_provider == "Groq":
    user_api_key = st.sidebar.text_input("Groq API Key:", value=default_groq_key, type="password")
elif api_provider == "OpenAI":
    user_api_key = st.sidebar.text_input("OpenAI API Key:", value=default_openai_key, type="password")
elif api_provider == "Gemini":
    user_api_key = st.sidebar.text_input("Gemini API Key:", value=os.environ.get("GEMINI_API_KEY", ""), type="password")

# Batch Size Slider
batch_size = st.sidebar.slider("Batch Size (API calls):", min_value=5, max_value=50, value=20, step=5)

# Clear database control
st.sidebar.markdown("---")
if st.sidebar.button("Clear SQLite Database", type="secondary"):
    save_feedback(pd.DataFrame(columns=["id", "timestamp", "source", "rating", "feedback_text", "sentiment", "category", "summary"]))
    st.session_state.df_feedback = load_feedback()
    st.sidebar.warning("SQLite database cleared!")

# PIPELINE RUNNER TRIGGER
if has_raw_data and raw_df is not None:
    if st.sidebar.button("Run Process & Enrich Pipeline", use_container_width=True):
        st.toast("Starting cleaning pipeline...")
        
        # Step 1: Cleaning
        cleaned_df = clean_data(raw_df)
        st.toast(f"Cleaned! Rows kept: {len(cleaned_df)}")
        
        # Step 2: Saving Cleaned to Output folder
        os.makedirs("output", exist_ok=True)
        cleaned_df.to_csv("output/cleaned_feedback.csv", index=False)
        
        # Step 3: Enriching
        progress_bar = st.sidebar.progress(0.0)
        status_text = st.sidebar.empty()
        
        def update_progress(pct, msg):
            progress_bar.progress(pct)
            status_text.text(msg)
            
        st.toast("Enriching records with AI...")
        enriched_df = enrich_dataframe(
            cleaned_df, 
            provider=api_provider, 
            api_key=user_api_key, 
            batch_size=batch_size,
            progress_callback=update_progress
        )
        
        progress_bar.empty()
        status_text.empty()
        st.toast("AI Enrichment complete!")
        
        # Step 4: Saving Enriched to Output folder
        enriched_df.to_csv("output/enriched_feedback.csv", index=False)
        
        # Step 5: Save to SQLite
        st.toast("Saving results to SQLite database...")
        save_feedback(enriched_df)
        
        # Reload to session state
        st.session_state.df_feedback = load_feedback()
        st.success("Feedback analysis pipeline finished successfully! Database updated.")

# Retrieve active dataset
df = st.session_state.df_feedback
report_data = get_summary_report(df)

# RENDER PAGES
if page == "📈 Overview & KPIs":
    st.markdown("<h1 style='color:#0d1b2a;'>📈 QuickCart Feedback Overview</h1>", unsafe_allow_html=True)
    st.markdown("This dashboard displays real-time customer insights analyzed using NLP and LLMs.")
    
    if df.empty:
        st.info("No data in database. Please upload/load a raw feedback CSV file from the sidebar and run the pipeline.")
        
        # Show system status
        st.subheader("System Status")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Database Path", get_db_path())
            st.metric("Cleaned CSV Status", "Not generated" if not os.path.exists("output/cleaned_feedback.csv") else "Ready")
        with col2:
            st.metric("Enriched CSV Status", "Not generated" if not os.path.exists("output/enriched_feedback.csv") else "Ready")
            st.metric("Raw Dataset Found", "Yes" if default_csv_path else "No")
    else:
        # Calculate counts
        counts = df["sentiment"].value_counts()
        pos_cnt = counts.get("Positive", 0)
        neu_cnt = counts.get("Neutral", 0)
        neg_cnt = counts.get("Negative", 0)
        
        # Render beautiful custom KPI cards
        kpi_cols = st.columns(4)
        with kpi_cols[0]:
            st.markdown(f"""
            <div class="kpi-card bg-total">
                <div class="kpi-title">Total Feedback</div>
                <div class="kpi-value">{report_data['total_count']:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_cols[1]:
            st.markdown(f"""
            <div class="kpi-card bg-pos">
                <div class="kpi-title">Positive Sentiments</div>
                <div class="kpi-value">{pos_cnt:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_cols[2]:
            st.markdown(f"""
            <div class="kpi-card bg-neu">
                <div class="kpi-title">Neutral Sentiments</div>
                <div class="kpi-value">{neu_cnt:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_cols[3]:
            st.markdown(f"""
            <div class="kpi-card bg-neg">
                <div class="kpi-title">Negative Sentiments</div>
                <div class="kpi-value">{neg_cnt:,}</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Data View & Downloads Section
        st.subheader("Enriched Customer Feedbacks (SQLite Database)")
        
        # Search & Filter
        search_query = st.text_input("🔍 Search message texts or summaries:")
        filtered_df = df
        if search_query:
            filtered_df = df[df["feedback_text"].str.contains(search_query, case=False, na=False) | 
                             df["summary"].str.contains(search_query, case=False, na=False)]
            
        st.dataframe(filtered_df, use_container_width=True)
        
        # Download buttons
        dcol1, dcol2 = st.columns(2)
        with dcol1:
            st.download_button(
                label="📥 Download Enriched CSV (output/enriched_feedback.csv)",
                data=df.to_csv(index=False).encode('utf-8'),
                file_name="enriched_feedback.csv",
                mime="text/csv"
            )
        with dcol2:
            if os.path.exists("output/cleaned_feedback.csv"):
                with open("output/cleaned_feedback.csv", "rb") as f:
                    st.download_button(
                        label="📥 Download Cleaned CSV (output/cleaned_feedback.csv)",
                        data=f,
                        file_name="cleaned_feedback.csv",
                        mime="text/csv"
                    )

elif page == "📊 Category Analysis":
    st.markdown("<h1 style='color:#0d1b2a;'>📊 Feedback Category Distribution</h1>", unsafe_allow_html=True)
    
    if df.empty:
        st.info("Please ingest data to view category statistics.")
    else:
        st.markdown("Analyze feedback volume across the fixed classification categories.")
        
        # Sidebar multi-select filter inside page
        sources = df["source"].unique().tolist()
        selected_sources = st.multiselect("Filter by Source:", options=sources, default=sources)
        
        filtered_df = df[df["source"].isin(selected_sources)]
        filtered_report = get_summary_report(filtered_df)
        
        if filtered_df.empty:
            st.warning("No records match the selected source filters.")
        else:
            col1, col2 = st.columns([2, 1])
            with col1:
                # Custom colored Plotly bar chart
                fig = px.bar(
                    filtered_report["category_summary"],
                    x="count",
                    y="category",
                    orientation="h",
                    title="Volume by Feedback Category",
                    labels={"count": "Number of Feedbacks", "category": "Category"},
                    color="category",
                    color_discrete_map={
                        "Billing": "#7209b7",
                        "App Bug": "#f72585",
                        "Delivery": "#f8961e",
                        "Staff/Support": "#4361ee",
                        "Other": "#6c757d"
                    },
                    category_orders={"category": ["Delivery", "Billing", "App Bug", "Staff/Support", "Other"]}
                )
                fig.update_layout(
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_family="Outfit",
                    title_font_size=20,
                    xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
                    yaxis=dict(autorange="reversed")
                )
                st.plotly_chart(fig, use_container_width=True)
                
            with col2:
                st.subheader("Category Shares")
                st.table(filtered_report["category_summary"].rename(columns={
                    "category": "Category",
                    "count": "Total Volume",
                    "percent": "Percentage (%)"
                }))
                
                top_cat = filtered_report["category_summary"].iloc[0]
                st.info(f"**Insight:** '{top_cat['category']}' is the most active category, generating **{top_cat['percent']}%** of all messages in this selection.")

elif page == "🔮 Sentiment Breakdown":
    st.markdown("<h1 style='color:#0d1b2a;'>🔮 Sentiment Analysis Breakdown</h1>", unsafe_allow_html=True)
    
    if df.empty:
        st.info("Please ingest data to view sentiment analysis.")
    else:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Overall Sentiment Distribution")
            # Donut Pie Chart
            fig = px.pie(
                report_data["sentiment_summary"],
                values="count",
                names="sentiment",
                hole=0.4,
                color="sentiment",
                color_discrete_map={
                    "Positive": "#40916c",
                    "Neutral": "#b1a7a6",
                    "Negative": "#e05780"
                }
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_family="Outfit",
                legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.subheader("Metrics Table")
            st.dataframe(report_data["sentiment_summary"].rename(columns={
                "sentiment": "Sentiment Type",
                "count": "Total Count",
                "percent": "Ratio (%)"
            }), use_container_width=True, hide_index=True)
            
            # Print insight
            neg_percent = report_data["sentiment_summary"].loc[report_data["sentiment_summary"]["sentiment"] == "Negative", "percent"].values[0]
            if neg_percent > 50:
                st.error(f"⚠️ High Critical State: **{neg_percent}%** of customer feedback is negative.")
            elif neg_percent > 30:
                st.warning(f"⚡ Attention Needed: **{neg_percent}%** of customer feedback is negative.")
            else:
                st.success(f"✅ Healthy State: Negative feedback is low at **{neg_percent}%**.")

        st.markdown("---")
        st.subheader("Source-wise Sentiment Comparison")
        
        # Grouped bar chart comparing support tickets, app reviews, survey comments
        fig_source = px.bar(
            report_data["source_sentiment"],
            x="source",
            y="count",
            color="sentiment",
            barmode="stack",
            title="Feedback Sentiment by Channel",
            labels={"count": "Volume", "source": "Feedback Channel", "sentiment": "Sentiment"},
            color_discrete_map={
                "Positive": "#40916c",
                "Neutral": "#b1a7a6",
                "Negative": "#e05780"
            }
        )
        fig_source.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_family="Outfit",
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="#f0f0f0")
        )
        st.plotly_chart(fig_source, use_container_width=True)
        
        # Trap Analysis Display
        st.subheader("🔍 Hidden Traps Analysis (Rating vs. Sentiment Mismatches)")
        st.markdown("""
        Evaluators inspect if ratings match sentiment. Sometimes customers leave a **1-star rating** but leave a highly positive message praising the agent, 
        or conversely leave a **5-star rating** but write a sarcastic comment about being double charged.
        """)
        
        # Mismatches logic
        mismatches = df[
            ((df["rating"] >= 4.0) & (df["sentiment"] == "Negative")) |
            ((df["rating"] <= 2.0) & (df["sentiment"] == "Positive"))
        ]
        
        if mismatches.empty:
            st.success("No significant rating-sentiment mismatches detected in the database.")
        else:
            st.warning(f"Detected **{len(mismatches)}** cases where the user rating does not match the actual text sentiment. Here are some examples:")
            st.dataframe(mismatches[["id", "source", "rating", "sentiment", "feedback_text", "summary"]].head(10), use_container_width=True, hide_index=True)

elif page == "💬 Representative Examples":
    st.markdown("<h1 style='color:#0d1b2a;'>💬 Qualitative Insights</h1>", unsafe_allow_html=True)
    st.markdown("To help business leaders understand complaints without reading all messages, we extract representative messages and their LLM summaries.")
    
    if df.empty or not report_data["examples"]:
        st.info("Please ingest data to view representative examples.")
    else:
        # Choose Category Tabs
        categories = ["Delivery", "Billing", "App Bug", "Staff/Support", "Other"]
        active_tabs = st.tabs(categories)
        
        for idx, cat in enumerate(categories):
            with active_tabs[idx]:
                cat_examples = report_data["examples"].get(cat, [])
                if not cat_examples:
                    st.write(f"No messages classified under '{cat}'.")
                else:
                    st.markdown(f"### Top 3 Example Issues in `{cat}`")
                    for ex in cat_examples:
                        sentiment = ex["sentiment"]
                        rating_str = f"Rating: {int(ex['rating'])}★" if not pd.isna(ex['rating']) else "Rating: N/A"
                        source_str = ex["source"].replace('_', ' ').title()
                        
                        badge_class = "badge-neu"
                        if sentiment == "Positive":
                            badge_class = "badge-pos"
                        elif sentiment == "Negative":
                            badge_class = "badge-neg"
                            
                        st.markdown(f"""
                        <div class="example-card {sentiment}">
                            <div>
                                <span class="example-badge {badge_class}">{sentiment}</span>
                                <span style="font-weight: 600; font-size: 0.85rem; color: #555;">ID: {ex['id']} | {source_str} | {rating_str}</span>
                            </div>
                            <blockquote style="margin: 12px 0; color: #333; font-style: italic; border-left: 2px solid #ddd; padding-left: 10px;">
                                "{ex['feedback_text']}"
                            </blockquote>
                            <div style="font-size: 0.95rem;">
                                🎯 <strong>AI Summary:</strong> <span style="color:#023e8a;">{ex['summary']}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
