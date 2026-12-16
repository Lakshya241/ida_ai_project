FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only runtime files needed by FastAPI + ML engine + frontend
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY scripts/agriguide_v2_engine.py ./scripts/agriguide_v2_engine.py
COPY models/district_feature_store.csv ./models/
COPY models/district_season_climate_store.csv ./models/
COPY models/nasa_season_weather_store.csv ./models/
COPY models/district_crop_covariance.joblib ./models/
COPY models/crop_recommendation_rl_bundle.joblib ./models/
COPY models/india_district_crop_rl_bundle.joblib ./models/
COPY models/agriguide_v2_bundle.joblib ./models/
COPY models/v2_metrics.json ./models/
COPY models/training_and_rl_metrics.json ./models/

# Non-root user compatible with Hugging Face Spaces (uid 1000)
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
