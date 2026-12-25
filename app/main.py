"""API FastAPI : détection d'anomalies, prévision de saturation et métriques Prometheus."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from app.detector import AnomalyDetector
from app.forecaster import hours_to_threshold
from app.metrics import (ANOMALY_SCORE, HOURS_TO_SATURATION, LATENCY, PREDICTIONS,
                         SAMPLE_VALUE)
from app.schemas import (ForecastRequest, ForecastResponse, MetricsSample,
                         PredictionResponse)
@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "models/isolation_forest.joblib"))
    app.state.detector = AnomalyDetector(model_path) if model_path.exists() else None
    yield
app = FastAPI(title="AIOps Anomaly Detector", version="1.0.0", lifespan=lifespan)
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.detector is not None}
@app.post("/predict", response_model=PredictionResponse)
def predict(sample: MetricsSample):
    detector = app.state.detector
    if detector is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    data = sample.model_dump()
    with LATENCY.time():
        result = detector.predict(data)
    PREDICTIONS.labels(result="anomaly" if result["is_anomaly"] else "normal").inc()
    ANOMALY_SCORE.set(result["score"])
    for name, value in data.items():
        SAMPLE_VALUE.labels(metric=name).set(value)
    return result
@app.post("/forecast", response_model=ForecastResponse)
def forecast(request: ForecastRequest):
    result = hours_to_threshold(request.values, request.step_minutes, request.threshold)
    hours = result["hours_to_threshold"]
    HOURS_TO_SATURATION.labels(metric=request.metric).set(-1 if hours is None else hours)
    return result
@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
