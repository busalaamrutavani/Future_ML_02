import streamlit as st  # pyre-ignore[21]
import pandas as pd  # pyre-ignore[21]
import pickle
import os
import sys

# Ensure current directory is in sys.path to import local modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import clean_text  # pyre-ignore[21]

st.set_page_config(page_title="Support Ticket Prediction", page_icon="🎫", layout="wide")

st.title("🎫 Support Ticket Classification Dashboard")
st.write("Upload your support ticket data to predict categories and priorities with the highest possible accuracy based on our trained models.")

# Load models and mappings
@st.cache_resource
def load_artifacts():
    try:
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("tfidf.pkl", "rb") as f:
            tfidf = pickle.load(f)
        with open("priority_map.pkl", "rb") as f:
            priority_map = pickle.load(f)
        return model, tfidf, priority_map
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

model, tfidf, priority_map = load_artifacts()

uploaded_file = st.file_uploader("Upload Ticket CSV (must contain 'text' and 'id' columns)", type=["csv"])

if uploaded_file is not None:
    # Read the data
    df = pd.read_csv(uploaded_file)
    
    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head())
    
    # Check if necessary columns exist
    if 'id' not in df.columns or 'text' not in df.columns:
        st.error("The uploaded CSV must contain 'id' and 'text' columns.")
    else:
        if st.button("Predict and Save Tickets"):
            if model and tfidf and priority_map:
                with st.spinner("Processing text and predicting..."):
                    # Preprocess text
                    df_clean = df.copy()
                    df_clean['cleaned_text'] = df_clean['text'].apply(clean_text)
                    df_clean['cleaned_text'] = df_clean['cleaned_text'].fillna('')
                    
                    # Vectorize
                    X_tfidf = tfidf.transform(df_clean['cleaned_text'])
                    
                    # Predict categories
                    predictions = model.predict(X_tfidf)
                    df_clean['predicted_category'] = predictions
                    
                    # Map to priorities
                    df_clean['predicted_priority'] = df_clean['predicted_category'].map(lambda cat: priority_map.get(cat, 'Low'))
                    
                    st.success("Predictions completed successfully!")
                    
                    # Display results
                    st.subheader("Predicted Ticket Details")
                    
                    # We can drop 'cleaned_text' for display to save space
                    display_df = df_clean.drop(columns=['cleaned_text'])
                    st.dataframe(display_df)
                    
                    # Analytics
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("### Category Distribution")
                        st.bar_chart(display_df['predicted_category'].value_counts())
                    
                    with col2:
                        st.write("### Priority Distribution")
                        st.bar_chart(display_df['predicted_priority'].value_counts())
                    
                    # Provide Download Button
                    csv_data = display_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Predicted Data (CSV)",
                        data=csv_data,
                        file_name="predicted_tickets.csv",
                        mime="text/csv",
                    )
            else:
                st.error("Models could not be loaded. Please ensure model.pkl, tfidf.pkl, and priority_map.pkl exist.")
