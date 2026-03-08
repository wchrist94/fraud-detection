# 💳 Real-Time Credit Card Fraud Detection API

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103.0-00a393)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-orange)
![MLflow](https://img.shields.io/badge/MLflow-2.7.1-blue)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ed)

## 📌 Overview
This project simulates a production-grade machine learning pipeline for a FinTech environment. It features an XGBoost model trained on highly imbalanced data to detect fraudulent transactions. The model is tracked via **MLflow** and served through a latency-optimized, strictly validated **FastAPI** endpoint running inside a **Docker** container.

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

## 📂 Project Structure
```text
├── api/
│   └── app.py              # FastAPI endpoint and business logic
├── scripts/
│   └── train.py            # Model training and MLflow tracking script
├── mlruns/                 # Local MLflow artifact storage
├── Dockerfile              # Containerization instructions
├── requirements.txt        # Python dependencies
└── README.md