import pandas as pd  # pyre-ignore[21]
import re
import nltk  # pyre-ignore[21]
from nltk.corpus import stopwords  # pyre-ignore[21]
from nltk.stem import WordNetLemmatizer  # pyre-ignore[21]
import os
import subprocess
import sys

# Ensure required NLTK resources are available
try:
    # First try checking if stopwords are found
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download('stopwords', quiet=True)

try:
    # wordnet is often zipped as wordnet.zip in newer NLTK, try both
    try:
        nltk.data.find('corpora/wordnet.zip')
    except LookupError:
        nltk.data.find('corpora/wordnet')
except LookupError:
    print("Downloading NLTK wordnet...")
    nltk.download('wordnet', quiet=True)

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # Remove PII tags like [NAME], [COMPANY], [LOCATION], [TICKET ID], [SERVER]
    text = re.sub(r'\[[A-Z\s]+\]', '', text)
    
    # Lowercase
    text = text.lower()
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenization & Stopword removal
    stop_words = set(stopwords.words('english'))
    # Adding some common Portuguese/Spanish/German stopwords manually or could expand
    # For now, stick to English as core, but the dataset is multilingual
    
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    
    return " ".join(tokens)

def preprocess_data(input_file, output_file):
    print(f"Preprocessing {input_file}...")
    df = pd.read_csv(input_file)
    df['cleaned_text'] = df['text'].apply(clean_text)
    df.to_csv(output_file, index=False)
    print(f"Saved cleaned data to {output_file}")

if __name__ == "__main__":
    preprocess_data("X_train.csv", "X_train_cleaned.csv")
    preprocess_data("X_test.csv", "X_test_cleaned.csv")
