import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import os
import json
from datetime import datetime
import re
import warnings
import time

# Ignore harmless pandas timezone warning
warnings.filterwarnings("ignore", message="Converting to PeriodArray/Index representation will drop timezone information")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY environment variable is not set. Please set it in your environment or Streamlit secrets.")

GROQ_MODEL = "llama-3.3-70b-versatile"

def analyze_review_groq(review_text):
    """Analyze sentiment and topics for a single review with better error handling"""
    if not review_text or pd.isna(review_text) or str(review_text).strip() == "":
        return "neutral", []
    
    review_text = str(review_text).strip()
    
    if len(review_text) > 2000:
        review_text = review_text[:2000] + "..."
    
    prompt = f"""
Analyze the sentiment and extract up to 3 main topics from this hotel review:

\"\"\"{review_text}\"\"\"

Respond ONLY in valid JSON format with this exact structure:
{{
  "sentiment": "positive/negative/neutral",
  "topics": ["topic1", "topic2", "topic3"]
}}

Choose sentiment from: positive, negative, neutral.
Choose topics from common hotel aspects like: staff, cleanliness, location, wifi, breakfast, room, service, amenities, value, comfort.
"""
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant for sentiment analysis. Always respond with valid JSON. Be concise and accurate."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 200
        }

        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code != 200:
            st.warning(f"Groq API error: {response.status_code} - {response.text}")
            return "neutral", []

        content = response.json()["choices"][0]["message"]["content"].strip()
        
        # Better JSON extraction with multiple attempts
        json_match = re.search(r'\{[^{}]*\{.*\}[^{}]*\}|\{.*\}', content, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                sentiment = parsed.get("sentiment", "neutral").lower()
                topics = parsed.get("topics", [])
                
                if sentiment not in ["positive", "negative", "neutral"]:
                    sentiment = "neutral"
                
                if not isinstance(topics, list):
                    topics = []
                    
                return sentiment, topics
            except json.JSONDecodeError:
                return "neutral", []
        else:
            return "neutral", []

    except requests.exceptions.Timeout:
        st.warning("Groq API request timed out")
        return "neutral", []
    except Exception as e:
        st.warning(f"Analysis failed for review: {str(e)[:100]}...")
        return "neutral", []

def generate_groq_summary(prompt: str) -> str:
    """Generate an AI summary using Groq API"""
    try:
        if not GROQ_API_KEY:
            return "Missing GROQ_API_KEY environment variable."

        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant that summarizes hotel reviews."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.5,
            "max_tokens": 400
        }

        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=45
        )

        if response.status_code != 200:
            return f"Groq API error: {response.status_code} - {response.text}"

        return response.json()["choices"][0]["message"]["content"].strip()

    except Exception as e:
        return f"Groq API error: {str(e)}"

# -----------------------------
# Streamlit UI setup
# -----------------------------
st.set_page_config(page_title="Hotel Review Analyzer", layout="wide")
st.title("🏨 Hotel Review Sentiment & Topic Analyzer")

# Add API key input as fallback
if not GROQ_API_KEY:
    st.sidebar.warning("GROQ_API_KEY not found in environment")
    api_key_input = st.sidebar.text_input("Enter Groq API Key:", type="password")
    if api_key_input:
        GROQ_API_KEY = api_key_input
        st.sidebar.success("API Key entered")
    else:
        st.sidebar.error("Please provide Groq API Key")

uploaded_file = st.file_uploader("Upload hotel_reviews.csv (must contain reviews.text and reviews.date)", type=["csv"])

# Initialize session state for analyzed data
if 'analyzed_data' not in st.session_state:
    st.session_state.analyzed_data = None
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False

if uploaded_file and GROQ_API_KEY:
    df = pd.read_csv(uploaded_file)

    required_cols = ['reviews.text', 'reviews.date']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {', '.join(missing_cols)}")
        st.stop()

    try:
        df['reviews.date'] = pd.to_datetime(
            df['reviews.date'].astype(str).str.replace('Z', '', regex=False),
            errors='coerce',
            utc=True
        )
        df['reviews.date'] = df['reviews.date'].dt.tz_localize(None)
        df = df.dropna(subset=['reviews.date'])
        df['month'] = df['reviews.date'].dt.to_period('M')
        df['month_str'] = df['month'].astype(str) 
    except Exception as e:
        st.error(f"Error processing dates: {e}")
        st.stop()

    st.write(f"📊 Dataset loaded: {len(df)} reviews")
    
    # Sample size selection
    sample_size = st.slider("Number of reviews to analyze:", 
                           min_value=10, 
                           max_value=min(200, len(df)), 
                           value=min(50, len(df)))
    
    if sample_size < len(df):
        df_sample = df.head(sample_size).copy()
        st.info(f"Will analyze first {sample_size} reviews")
    else:
        df_sample = df.copy()

    # Analysis Section
    if not st.session_state.analysis_complete:
        if st.button("🚀 Start Analysis", type="primary"):
            st.info(f"⏳ Analyzing {len(df_sample)} reviews")
            
            sentiments, topics_list = [], []
            progress_bar = st.progress(0)
            status_text = st.empty()

            # Analyze each review with progress
            for idx, text in enumerate(df_sample['reviews.text']):
                status_text.text(f"Processing review {idx+1}/{len(df_sample)}...")
                sentiment, topics = analyze_review_groq(text)
                sentiments.append(sentiment)
                # Store topics as list for better filtering
                topics_list.append(topics if topics else [])
                
                # Update progress
                progress_bar.progress((idx + 1) / len(df_sample))
                
                # Small delay to avoid rate limiting
                time.sleep(0.2)

            progress_bar.empty()
            status_text.empty()
            
            df_sample['sentiment'] = sentiments
            df_sample['topics'] = topics_list
            # Create a string version for display
            df_sample['topics_str'] = df_sample['topics'].apply(lambda x: ', '.join(x) if x else 'No topics')

            # Store in session state
            st.session_state.analyzed_data = df_sample
            st.session_state.analysis_complete = True
            st.success("✅ Analysis complete!")
            st.rerun()

    # Display Results Section (only after analysis)
    if st.session_state.analysis_complete and st.session_state.analyzed_data is not None:
        df_sample = st.session_state.analyzed_data
        
        # Display results metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Reviews Analyzed", len(df_sample))
        with col2:
            positive_count = (df_sample['sentiment'] == 'positive').sum()
            st.metric("Positive Reviews", positive_count)
        with col3:
            negative_count = (df_sample['sentiment'] == 'negative').sum()
            st.metric("Negative Reviews", negative_count)

        st.sidebar.title("Filter Options")
        
        # Get all unique topics from the lists (not from concatenated string)
        all_topics = sorted(set([topic for sublist in df_sample['topics'] for topic in sublist if topic]))
        selected_topic = st.sidebar.selectbox("🔎 Filter by Topic", ["All"] + all_topics)
        
        # Get available months
        available_months = sorted(df_sample['month_str'].unique())
        selected_month = st.sidebar.selectbox("🗓️ Filter by Month", ["All"] + available_months)

        filtered_df = df_sample.copy()
        if selected_topic != "All":
            filtered_df = filtered_df[filtered_df['topics'].apply(lambda topics: selected_topic in topics)]
        if selected_month != "All":
            filtered_df = filtered_df[filtered_df['month_str'] == selected_month]

        st.write(f"**Filtered Results:** {len(filtered_df)} reviews "
                f"{'about ' + selected_topic if selected_topic != 'All' else ''} "
                f"{'from ' + selected_month if selected_month != 'All' else ''}")

        # -----------------------------
        # Annotated Reviews
        # -----------------------------
        st.subheader("📄 Annotated Reviews")
        if len(filtered_df) > 0:
            st.dataframe(filtered_df[['reviews.date', 'reviews.text', 'sentiment', 'topics_str']].head(20))
        else:
            st.info("No reviews match the current filters")

        # -----------------------------
        # Sentiment Trend (for filtered data)
        # -----------------------------
        st.subheader("📈 Sentiment Trend Over Time")
        if len(filtered_df) > 0 and len(filtered_df['month'].unique()) > 1:
            trend = filtered_df.groupby(['month', 'sentiment']).size().unstack(fill_value=0).astype(float)
            trend = trend.reset_index()
            trend['month'] = trend['month'].astype(str)
            trend_melted = trend.melt(id_vars='month', var_name='sentiment', value_name='count')

            plt.figure(figsize=(12, 6))
            sns.lineplot(data=trend_melted, x='month', y='count', hue='sentiment', marker='o')
            plt.title(f"Sentiment Trend {f'for {selected_topic} ' if selected_topic != 'All' else ''}{f'in {selected_month}' if selected_month != 'All' else 'Over Time'}")
            plt.xlabel("Month")
            plt.ylabel("Number of Reviews")
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(plt.gcf())
            plt.clf()
        else:
            st.info("Not enough time periods to show trend with current filters")

        # -----------------------------
        # Sentiment Distribution (for filtered data)
        # -----------------------------
        st.subheader("🥧 Sentiment Distribution")
        if len(filtered_df) > 0:
            fig, ax = plt.subplots(figsize=(5, 3))
            filtered_df['sentiment'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax)
            plt.title(f"Sentiment Distribution {f'for {selected_topic} ' if selected_topic != 'All' else ''}{f'in {selected_month}' if selected_month != 'All' else ''}")
            st.pyplot(fig)
        else:
            st.info("No data to show sentiment distribution")

        # -----------------------------
        # Topic Frequency Analysis
        # -----------------------------
        st.subheader("📊 Topic Frequency")
        if len(filtered_df) > 0:
            # Count topic frequencies
            topic_counts = {}
            for topics in filtered_df['topics']:
                for topic in topics:
                    topic_counts[topic] = topic_counts.get(topic, 0) + 1
            
            if topic_counts:
                topic_df = pd.DataFrame(list(topic_counts.items()), columns=['Topic', 'Count']).sort_values('Count', ascending=False)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.barplot(data=topic_df.head(10), x='Count', y='Topic', ax=ax)
                plt.title(f"Most Frequent Topics {f'in {selected_month}' if selected_month != 'All' else ''}")
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.info("No topics found in the filtered reviews")
        else:
            st.info("No data to show topic frequency")

        # -----------------------------
        # Cross-tabulation of Sentiment vs Topics
        # -----------------------------
        st.subheader("🔍 Sentiment by Topic")
        if len(filtered_df) > 0 and selected_topic == "All":
            # Create expanded dataframe with one row per topic
            expanded_data = []
            for idx, row in filtered_df.iterrows():
                for topic in row['topics']:
                    expanded_data.append({
                        'topic': topic,
                        'sentiment': row['sentiment'],
                        'month': row['month_str']
                    })
            
            if expanded_data:
                expanded_df = pd.DataFrame(expanded_data)
                sentiment_by_topic = pd.crosstab(expanded_df['topic'], expanded_df['sentiment'])
                
                if not sentiment_by_topic.empty:
                    # Get top 10 topics by total count
                    top_topics = sentiment_by_topic.sum(axis=1).sort_values(ascending=False).head(10).index
                    sentiment_by_topic = sentiment_by_topic.loc[top_topics]
                    
                    fig, ax = plt.subplots(figsize=(12, 8))
                    sentiment_by_topic.plot(kind='bar', ax=ax, stacked=True)
                    plt.title("Sentiment Distribution by Topic")
                    plt.xlabel("Topic")
                    plt.ylabel("Number of Reviews")
                    plt.xticks(rotation=45)
                    plt.legend(title='Sentiment')
                    plt.tight_layout()
                    st.pyplot(fig)
                else:
                    st.info("No data for sentiment by topic analysis")
            else:
                st.info("No topic data available for cross-analysis")

        # -----------------------------
        # Download analyzed CSV
        # -----------------------------
        csv = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Filtered CSV", csv, f"filtered_reviews_{selected_topic if selected_topic != 'All' else 'all'}_{selected_month if selected_month != 'All' else 'all_months'}.csv", "text/csv")

        # -----------------------------
        # AI Summary (for filtered data)
        # -----------------------------
        st.subheader("🤖 AI Summary & Insights")
        sample_reviews = filtered_df['reviews.text'].tolist()[:15]
        if len(sample_reviews) > 0:
            filter_description = f"reviews {f'about {selected_topic} ' if selected_topic != 'All' else ''}{f'from {selected_month}' if selected_month != 'All' else ''}"
            
            default_prompt = f"""
You are an expert hotel review analyst. Analyze these {len(sample_reviews)} hotel reviews ({filter_description}) and provide:

1. Overall sentiment summary for this subset
2. Main positive aspects mentioned
3. Main complaints or negative aspects  
4. Key topics that appear frequently
5. Any notable trends or patterns specific to this filtered set

Reviews to analyze:
{chr(10).join(['- ' + str(review) for review in sample_reviews])}

Be concise but informative, focusing on actionable insights for hotel management.
"""
            with st.spinner("Generating AI summary..."):
                summary = generate_groq_summary(default_prompt)

            st.text_area("Summary:", summary, height=300)
        else:
            st.info("No reviews to summarize with current filters")

        # -----------------------------
        # Reset button to start over
        # -----------------------------
        if st.button("🔄 Start New Analysis"):
            st.session_state.analyzed_data = None
            st.session_state.analysis_complete = False
            st.rerun()

else:
    if not GROQ_API_KEY:
        st.error("Please provide a Groq API Key to continue")
    else:
        st.info("☝️ Upload a CSV file to get started.")