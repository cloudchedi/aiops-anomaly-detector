"""Métriques Prometheus exposées par l'API elle-même (observabilité du service d'IA)."""
from prometheus_client import Counter, Gauge, Histogram
PREDICTIONS = Counter("aiops_predictions_total", "Nombre de prédictions", ["result"])
ANOMALY_SCORE = Gauge("aiops_last_anomaly_score", "Dernier score d'anomalie (bas = anormal)")
LATENCY = Histogram("aiops_prediction_latency_seconds", "Latence de /predict")
SAMPLE_VALUE = Gauge("aiops_sample_value", "Dernière valeur reçue par métrique", ["metric"])
HOURS_TO_SATURATION = Gauge(
    "aiops_hours_to_saturation",
    "Heures avant saturation prévue (-1 = pas de saturation prévue)", ["metric"])

