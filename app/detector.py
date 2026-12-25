"""Chargement du modèle entraîné et prédiction sur un échantillon de métriques."""
from pathlib import Path
import joblib
import pandas as pd
from app.config import FEATURES
class AnomalyDetector:
    def __init__(self, model_path: Path):
        self.pipeline = joblib.load(model_path)
    def predict(self, sample: dict) -> dict:
        X = pd.DataFrame([sample], columns=FEATURES)
        score = float(self.pipeline.decision_function(X)[0])  # plus bas = plus anormal
        is_anomaly = bool(self.pipeline.predict(X)[0] == -1)
        return {"is_anomaly": is_anomaly, "score": score}
