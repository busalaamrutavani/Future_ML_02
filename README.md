# Support Ticket Classification & Prioritization System

## 🔍 Overview
This repository contains a Machine Learning system designed to optimize customer support operations. By automatically classifying incoming tickets and assigning priorities, businesses can reduce response times and ensure that critical issues are addressed first.

## 🎯 Key Features
- **Automatic Classification**: Categorizes tickets into 7 IT-specific classes (e.g., Active Directory, O365, Software).
- **Smart Prioritization**: Assigns priority levels (High, Medium, Low) based on the predicted impact and urgency of the ticket category.
- **Interactive Dashboard**: Uses Streamlit to provide an intuitive UI for uploading ticket data (CSV) and automatically generating predictions and visualizations.
- **NLP Pipeline**: Includes custom text cleaning to handle multilingual data and remove Personal Identifiable Information (PII).
- **Performance Analysis**: Provides detailed metrics and a confusion matrix to monitor classification accuracy.

## 📁 Repository Structure
- `app.py`: The Streamlit dashboard application for uploading and classifying new tickets.
- `main.py`: The main orchestrator script that verifies dependencies, runs preprocessing, trains models, and launches the dashboard.
- `preprocessing.py`: Handles text cleaning, tokenization, and PII removal.
- `train_model.py`: Script to train the Logistic Regression model and generate evaluation metrics.
- `model.pkl`: The serialized classification model.
- `tfidf.pkl`: The TF-IDF vectorizer used for text featurization.
- `priority_map.pkl`: Dictionary used for category-to-priority mapping.
- `confusion_matrix.png`: Visual report of the model's prediction accuracy.

## 🚀 Getting Started

### Prerequisites
- Python 3.12+
- Packages: `streamlit`, `pandas`, `scikit-learn`, `nltk`, `spacy`, `matplotlib`, `seaborn`

### ⚡ Single-Command Execution (Windows)
This project is fully automated. You don't need to manually install packages or run multiple scripts. 

Simply **double-click** the `run_project.bat` file in the `ml_02` folder, or run it via terminal:
```powershell
.\run_project.bat
```

### What the script does:
1.  **Checks Dependencies**: `main.py` automatically checks and installs any missing packages (`streamlit`, `pandas`, `scikit-learn`, `nltk`, etc.).
2.  **Prepares Data**: Downloads missing NLP resources natively using Python (like `stopwords`, `wordnet`) if they aren't already locally cached.
3.  **Executes Pipeline**: Runs the full cleaning, vectorization, and model training pipeline.
4.  **Launches Dashboard**: At the very end, it automatically opens the `Streamlit` classification dashboard in your default browser.

### Manual Step-by-Step Execution
1. **Preprocessing**:
   ```bash
   C:\Users\user\OneDrive\Desktop\Amruta\ml_01\python_portable\python.exe preprocessing.py
   ```
2. **Training**:
   ```bash
   C:\Users\user\OneDrive\Desktop\Amruta\ml_01\python_portable\python.exe train_model.py
   ```

## 📊 Model Performance
The current model achieves an **overall accuracy of 78%** (an improvement over the initial 77% baseline).
- **Class Imbalance Addressed**: By implementing balanced class weights, the model significantly improved its recall for underrepresented categories:
  - `Active Directory` recall jumped from **27% to 69%**.
  - `Software` recall jumped from **38% to 62%**.
- **High Recall (70%) & Precision (86%)** for `Support general` ensures that broad queries are captured appropriately without overwhelming the category.
- **High Precision (100%)** for `Fileservice` minimizes false positives in critical file system requests.

## 🛠️ Recent Updates & Bug Fixes
- **Streamlit Dashboard Added (`app.py`)**: Users can now use the model via a simple UI instead of the command line.
- **Improved Script Startup**: Redundant NLTK wordnet downloads were patched making the application open instantly.
- **Unified Pipeline (`main.py`)**: `main.py` dynamically handles all dependency checks, pipeline execution, and dashboard initialization.
- **Module Resolution Fix (`main.py`)**: Fixed a `ModuleNotFoundError` by ensuring `preprocessing` processes successfully resolve by dynamically appending the script's base directory to `sys.path`.

## 💼 Business Impact
By deploying this system, support teams can:
- **Reduce Backlog**: Automate the tedious process of manual sorting.
- **Improve SLA Compliance**: Ensure "High" priority issues like account lockouts are surfaced immediately.
- **Data-Driven Insights**: Analyze class-wise performance to identify common pain points in the product or service.
