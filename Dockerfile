# Use a slim Python image
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Install system dependencies required for ML libraries
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*

# Copy requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your code and the MLflow runs folder
COPY scripts/app.py .
COPY mlruns/ ./mlruns/

# Expose the port FastAPI runs on
EXPOSE 8000

# Run Uvicorn with multiple workers for production traffic
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]