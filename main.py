import os
import sys
import subprocess

# Ensure current directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import preprocess_data  # pyre-ignore[21]
from train_model import train_and_evaluate  # pyre-ignore[21]

def install_dependencies():
    print("--- Checking Dependencies ---")
    required_packages = ["streamlit", "pandas", "scikit-learn", "nltk", "spacy", "matplotlib", "seaborn"]
    try:
        # Check if they are installed, if not, install them
        subprocess.check_call([sys.executable, "-m", "pip", "install", *required_packages])
        print("Dependencies checked/installed.\n")
    except Exception as e:
        print(f"Error checking dependencies: {e}")

def main():
    install_dependencies()
    print("--- Starting Support Ticket Classification Pipeline ---")
    
    # 1. Preprocessing
    print("\n[Step 1/2] Preprocessing data...")
    try:
        preprocess_data("X_train.csv", "X_train_cleaned.csv")
        preprocess_data("X_test.csv", "X_test_cleaned.csv")
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        return

    # 2. Training and Evaluation
    print("\n[Step 2/2] Training and evaluating model...")
    try:
        train_and_evaluate()
    except Exception as e:
        print(f"Error during training: {e}")
        return

    print("\n--- Pipeline Completed Successfully! ---")
    print("You can view the results in 'confusion_matrix.png' and performance metrics above.")
    
    # 3. Launch Dashboard
    print("\n[Step 3/3] Launching Streamlit Dashboard...")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
    except Exception as e:
        print(f"Error launching dashboard: {e}")

if __name__ == "__main__":
    main()
