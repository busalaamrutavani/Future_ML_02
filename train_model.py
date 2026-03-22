import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

def train_and_evaluate():
    # Load data
    X_train_df = pd.read_csv("X_train_cleaned.csv")
    y_train_df = pd.read_csv("y_train.csv")
    X_test_df = pd.read_csv("X_test_cleaned.csv")
    y_test_df = pd.read_csv("y_test.csv")

    # Ensure alignment on ID (sorting for safety)
    X_train_df = X_train_df.sort_values('id')
    y_train_df = y_train_df.sort_values('id')
    X_test_df = X_test_df.sort_values('id')
    y_test_df = y_test_df.sort_values('id')

    # Fill NaNs in text
    X_train_df['cleaned_text'] = X_train_df['cleaned_text'].fillna('')
    X_test_df['cleaned_text'] = X_test_df['cleaned_text'].fillna('')

    X_train = X_train_df['cleaned_text']
    y_train = y_train_df['category_truth']
    X_test = X_test_df['cleaned_text']
    y_test = y_test_df['category_truth']

    # TF-IDF Vectorization
    print("Vectorizing text...")
    tfidf = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Train Model
    print("Training Logistic Regression model...")
    model = LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced')
    model.fit(X_train_tfidf, y_train)

    # Predictions
    y_pred = model.predict(X_test_tfidf)

    # Priority Assignment Logic (Rule-based)
    # Mapping certain categories to higher priority
    priority_map = {
        'Active Directory': 'High',
        'Fileservice': 'Medium',
        'Software': 'Medium',
        'O365': 'Medium',
        'Computer-Services': 'Low',
        'Support general': 'Low',
        'EOL': 'Low'
    }

    y_pred_priority = [priority_map.get(cat, 'Low') for cat in y_pred]

    # Evaluation
    print("\nModel Evaluation Results (Category):")
    report = classification_report(y_test, y_pred)
    print(report)

    print("\nPredicted Priority Distribution:")
    priority_counts = pd.Series(y_pred_priority).value_counts()
    print(priority_counts)

    # Confusion Matrix Visualization
    plt.figure(figsize=(12, 8))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title('Support Ticket Classification Confusion Matrix')
    plt.ylabel('Actual Category')
    plt.xlabel('Predicted Category')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved as 'confusion_matrix.png'")

    # Save models and mapping
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('tfidf.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    with open('priority_map.pkl', 'wb') as f:
        pickle.dump(priority_map, f)
    print("Model, Vectorizer, and Priority Map saved.")

if __name__ == "__main__":
    train_and_evaluate()
