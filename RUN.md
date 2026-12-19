# How to Run Project 3 — PyTorch + Optuna + MLflow

## 1. One-Time Setup

Open PowerShell inside the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(If you are using the shared virtual environment from `stage1_kit`, replace `.\.venv\Scripts\python.exe` with `..\stage1_kit\.venv\Scripts\python.exe`.)*

---

## 2. Run Everything in One Command

```powershell
.\.venv\Scripts\python.exe pipeline/01_train_tune_mlflow.py; .\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 3. Run Step by Step

```powershell
# Train PyTorch MLP, tune with Optuna, log to MLflow & evaluate on test set
.\.venv\Scripts\python.exe pipeline/01_train_tune_mlflow.py

# Run tests
.\.venv\Scripts\python.exe -m pytest tests --basetemp=.pytest_tmp -q

# Open MLflow UI (http://127.0.0.1:5000)
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db

# Launch Streamlit dashboard (open in a second PowerShell window -> http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 4. Quick Live Prediction Check (from MLflow)

```powershell
.\.venv\Scripts\python.exe -c "import joblib, mlflow.pytorch; from stage3 import predict_code_pair; mlflow.set_tracking_uri('sqlite:///mlflow.db'); m = mlflow.pytorch.load_model('runs:/92c52ceafb8646879587c60b5d15555b/model'); s = joblib.load('models/feature_scaler.joblib'); print(predict_code_pair(m, s, 'def f(n): return sum(range(n))\n', 'def g(n): return sum(range(n))\n'))"
```
