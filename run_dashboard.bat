@echo off
set "PYTHON_PATH=C:\Users\user\OneDrive\Desktop\Amruta\ml_01\python_portable\python.exe"

echo --- Checking Dependencies ---
echo Installing required packages using portable Python...
"%PYTHON_PATH%" -m pip install streamlit pandas scikit-learn nltk

echo.
echo --- Starting Streamlit Dashboard ---
"%PYTHON_PATH%" -m streamlit run app.py

echo.
echo --- Process Complete ---
pause
