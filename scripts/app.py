from fastapi import FastAPI, Depends, HTTPException, Security
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, conlist
import mlflow.xgboost
import pandas as pd
import os
import mlflow

app = FastAPI(title="Fraud Detection API")

# --- Security Setup ---
API_KEY = os.getenv("API_KEY")

# Fail fast: If the server boots up without an API key, crash immediately
if not API_KEY:
    raise ValueError("API_KEY environment variable is not set! The server cannot start securely.")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)

def get_api_key(api_key_header: str = Security(api_key_header)):
    if api_key_header != API_KEY:
        raise HTTPException(status_code=403, detail="Could not validate credentials")
    return api_key_header

# --- Load Model ---
MODEL_URI = "/app/mlruns/1/models/m-c3332c15a9d64148a6e93b3a4ef05708/artifacts"

# Load the model directly from disk
try:
    print(f"Attempting to load model directly from {MODEL_URI}...")
    model = mlflow.xgboost.load_model(MODEL_URI)
    print("Model loaded successfully!")
except Exception as e:
    raise RuntimeError(f"Failed to load model. Error: {e}")

# --- Pydantic Schema ---
class Transaction(BaseModel):
    Time: float
    # We use a constrained list for V1-V28 to keep the code clean
    v_features: conlist(float, min_length=28, max_length=28) 
    Amount: float

@app.post("/predict")
async def predict_fraud(transaction: Transaction, api_key: str = Depends(get_api_key)):
    # Reconstruct the data exactly how the model expects it
    features = [transaction.Time] + transaction.v_features + [transaction.Amount]
    
    # XGBoost expects a Pandas DataFrame with the original column names
    columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    input_df = pd.DataFrame([features], columns=columns)
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    # Return Business Logic
    status = "REVIEW" if probability > 0.5 and probability < 0.8 else ("DECLINE" if probability >= 0.8 else "APPROVE")
    
    return {
        "transaction_status": status,
        "fraud_probability": float(probability),
        "is_fraud": bool(prediction)
    }