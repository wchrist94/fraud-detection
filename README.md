# 💳 Real-Time Credit Card Fraud Detection API

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103.0-00a393)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-orange)
![MLflow](https://img.shields.io/badge/MLflow-2.7.1-blue)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ed)
![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-2088FF)

## 📌 Overview
This project simulates a production-grade machine learning pipeline for a FinTech environment. It features an XGBoost model trained on highly imbalanced data to detect fraudulent transactions. The model is tracked via **MLflow** and served through a latency-optimized, strictly validated **FastAPI** endpoint running inside a **Docker** container. It includes a complete CI pipeline using **GitHub Actions**.

## 💼 Business Value & Logic
In fraud detection, model accuracy is not the primary metric. The system is optimized for **Recall** (catching actual fraud) while monitoring **Precision** (minimizing false positives that block legitimate customers). 

The API translates raw ML probabilities into actionable business logic under 100ms:
* **APPROVE (< 50% probability):** Transaction processes normally.
* **REVIEW (50% - 80% probability):** Transaction processes but is flagged for asynchronous human review.
* **DECLINE (> 80% probability):** Transaction is instantly blocked.

## 🏗️ Architecture & Tech Stack
* **Machine Learning:** XGBoost, Scikit-Learn, Pandas
* **MLOps / Experiment Tracking:** MLflow
* **Backend / API Management:** FastAPI, Pydantic, Uvicorn
* **Infrastructure:** Docker (multi-worker configuration)
* **CI/CD:** GitHub Actions



## 📂 Project Structure
```text
├── .github/workflows/      # CI/CD pipeline configuration
├── api/
│   └── app.py              # FastAPI endpoint and business logic
├── scripts/
│   └── train.py            # Model training and MLflow tracking script
├── mlruns/                 # Local MLflow artifact storage (ignored in git)
├── data/                   # Kaggle dataset (ignored in git)
├── Dockerfile              # Containerization instructions
├── requirements.txt        # Python dependencies
└── README.md
```

## 🚀 How to Use

Follow these steps to run the fraud detection API locally. The application is fully containerized, so you only need [Docker](https://www.docker.com/) installed on your machine.

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/fraud-detection-api.git
cd fraud-detection-api
```

### 2. Set Up Your Environment Variables
The API is secured and requires an API key to process requests. Create a `.env` file in the root directory to store your local secret.
```bash
# Create a .env file and add your custom key
echo "API_KEY=randomAPIKey" > .env
```

### 3. Generate the ML Model (Optional)
*Note: If you want to train the model from scratch instead of using a pre-existing artifact:*
1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into the `data/` folder.
2. Run `python scripts/train.py` to generate a new model in the `mlruns/` directory.

### 4. Build and Run the Docker Container
Build the image and start the FastAPI server with 2 Uvicorn workers. We pass the `.env` file directly into the container for secure access.
```bash
docker build -t fraud-api .
docker run --env-file .env -p 8000:8000 fraud-api
```
*The server is now running at `http://localhost:8000`*

---

## 🧪 Testing the API

You can test the real-time prediction endpoint using `cURL` or Postman. Make sure to include the `X-API-Key` header!

**Send a Test Transaction (cURL):**
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "X-API-Key: super-secret-key-123" \
     -H "Content-Type: application/json" \
     -d '{
           "Time": 0.0,
           "v_features": [-1.359807, -0.072781, 2.536347, 1.378155, -0.338321, 0.462388, 0.239599, 0.098698, 0.363787, 0.090794, -0.551600, -0.617801, -0.991390, -0.311169, 1.468177, -0.470401, 0.207971, 0.025791, 0.403993, 0.251412, -0.018307, 0.277838, -0.110474, 0.066928, 0.128539, -0.189115, 0.133558, -0.021053], 
           "Amount": 149.62
         }'
```

**Expected JSON Response:**
```json
{
    "transaction_status": "APPROVE",
    "fraud_probability": 0.0015,
    "is_fraud": false
}
```

## 📖 Interactive Documentation
Because this API is built with FastAPI, interactive documentation is generated automatically. 

While the Docker container is running, open your browser and navigate to:
👉 **[http://localhost:8000/docs](http://localhost:8000/docs)**

Here, you can authorize using your API key and test the endpoint directly from your browser without needing a terminal.