FROM python:3.11-slim

# XGBoost needs the OpenMP runtime, which slim images don't include
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the app and the saved model files
COPY app.py churn_model.pkl preprocessor.pkl ./

# Run as a non-root user
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Render sets $PORT; fall back to 8000 for local runs
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]