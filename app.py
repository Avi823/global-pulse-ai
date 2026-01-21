import streamlit as st
import pandas as pd
import re
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from datetime import datetime, timedelta

# --- 1. SETUP ---
st.set_page_config(page_title="Global Pulse AI", layout="wide", page_icon="📡")

# Initialize Analyzers
vader_analyzer = SentimentIntensityAnalyzer()

# --- 2. HELPER FUNCTIONS ---
def clean_text(text):
    """
    Basic cleaning to remove HTML tags, newlines, and common artifacts.
    """
    if not text: return ""
    text = re.sub(r'<.*?>', '', text)  # Remove HTML tags
    text = re.sub(r'\s+', ' ', text)   # Remove extra whitespace/newlines
    text = text.replace("...", "")     # Remove ellipses
    return text.strip()

def get_hybrid_sentiment(title, description):
    """
    Combines VADER and TextBlob for higher accuracy.
    Weights the Title more heavily than the description.
    """
    clean_title = clean_text(title)
    clean_desc = clean_text(description)
    
    full_text = f"{clean_title}. {clean_title}. {clean_desc}"
    
    vader_score = vader_analyzer.polarity_scores(full_text)['compound']
    blob_score = TextBlob(full_text).sentiment.polarity
    final_score = (vader_score + blob_score) / 2
    
    return final_score

# --- 3. SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Control Panel")
    # Using type="password" to hide key on screen, remove if you prefer visible
    api_key = st.text_input("Enter NewsAPI Key", type="password") 
    topic = st.text_input("Community Topic", "Cybersecurity")
    limit = st.slider("Max Articles", 5, 50, 15)
    run_btn = st.button("Analyze Sentiment", use_container_width=True)

# --- 4. THE ENGINE ---
def run_smart_audit(key, query, count):
    try:
        newsapi = NewsApiClient(api_key=key)
        past_date = (datetime.now() - timedelta(days=28)).strftime('%Y-%m-%d')
        
        data = newsapi.get_everything(q=query, 
                                      from_param=past_date, 
                                      language='en', 
                                      sort_by='relevancy', 
                                      page_size=count)
        
        if data['status'] == 'ok':
            articles = data['articles']
            if not articles: return pd.DataFrame()
            
            rows = []
            for art in articles:
                title = art.get('title', "")
                desc = art.get('description') or "" 
                # [UPDATED] Extract the URL
                url_link = art.get('url', "") 
                
                score = get_hybrid_sentiment(title, desc)
                
                if score >= 0.2: 
                    mood = "Positive🟢"
                elif score <= -0.2: 
                    mood = "Negative🔴"
                else: 
                    mood = "Neutral🟡"
                
                rows.append({
                    "Source": art['source']['name'],
                    "Headline": title,
                    "AI_Score": round(score, 2),
                    "Vibe": mood,
                    "Published": art['publishedAt'][:10],
                    "Link": url_link  # [UPDATED] Add URL to dataframe
                })
            return pd.DataFrame(rows)
        else:
            st.error(f"API Error: {data.get('message', 'Unknown error')}")
            return None
    except Exception as e:
        st.error(f"System Error: {e}")
        return None

# --- 5. DASHBOARD ---
st.title("📡 Global Pulse: AI Media Auditor")

if run_btn:
    if not api_key:
        st.warning("Please provide an API Key.")
    else:
        with st.spinner("Triangulating sentiment data..."):
            df = run_smart_audit(api_key, topic, limit)
            
            if df is not None and not df.empty:
                st.balloons()
                
                # Metrics
                m1, m2, m3 = st.columns(3)
                avg_score = df['AI_Score'].mean() 
                
                delta_color = "normal"
                if avg_score > 0.2: delta_color = "normal"
                elif avg_score < -0.2: delta_color = "inverse"
                
                m1.metric("Avg Sentiment", f"{avg_score:.2f}", delta_color=delta_color)
                m2.metric("Articles Analyzed", len(df))
                m3.metric("Dominant Source", df['Source'].mode()[0] if not df['Source'].empty else "N/A")

                st.divider()
                
                # Charts
                c1, c2 = st.columns([2, 1])
                
                with c1:
                    st.subheader("Data Feed")
                    # [UPDATED] Added LinkColumn config
                    st.dataframe(
                        df, 
                        column_config={
                            "AI_Score": st.column_config.ProgressColumn(
                                "Sentiment Score",
                                help="Hybrid Score: -1 (Neg) to +1 (Pos)",
                                format="%.2f",
                                min_value=-1,
                                max_value=1,
                            ),
                            "Link": st.column_config.LinkColumn(
                                "Read Article",
                                help="Click to visit source",
                                validate="^https://.*",
                                display_text="🔗 Open Source"
                            )
                        },
                        use_container_width=True
                    )
                
                with c2:
                    st.subheader("Vibe Distribution")
                    st.bar_chart(df['Vibe'].value_counts(), color="#FF4B4B")
                
                # Export
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Report", data=csv, file_name="smart_audit.csv", use_container_width=True)
            else:
                st.info("No results found. Try a broader topic.")