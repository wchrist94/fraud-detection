import pandas as pd
import xgboost as xgb
import mlflow
import mlflow.xgboost
from sklearn.model_selection import train_test_split
from pathlib import Path
from sklearn.metrics import precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Construct exact paths
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MLRUNS_PATH = PROJECT_ROOT / "mlruns"

# Load Data
df = pd.read_csv(str(DATA_PATH))
X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Set up MLflow
mlflow.set_experiment("Fraud_Detection_XGBoost")

with mlflow.start_run():
    # Train Model (scale_pos_weight handles the massive data imbalance)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "scale_pos_weight": 100, 
        "max_depth": 4
    }
    
    mlflow.log_params(params)
    
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    recall = recall_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("precision", precision)
    
    # Save the Model
    mlflow.xgboost.log_model(model, "fraud_model")
    print(f"Model trained! Recall: {recall:.2f}, Precision: {precision:.2f}")