"""Schémas de validation des requêtes et réponses de l'API (Pydantic)."""
from typing import Literal, Optional
from pydantic import BaseModel, Field
class MetricsSample(BaseModel):
    cpu: float = Field(ge=0, le=100, description="Utilisation CPU (%)")
    ram: float = Field(ge=0, le=100, description="Utilisation mémoire (%)")
    disk: float = Field(ge=0, le=100, description="Utilisation disque (%)")
    network: float = Field(ge=0, description="Trafic réseau entrant (KB/s)")
class PredictionResponse(BaseModel):
    is_anomaly: bool
    score: float
class ForecastRequest(BaseModel):
    metric: Literal["cpu", "ram", "disk"] = "disk"
    values: list[float] = Field(min_length=10)
    step_minutes: float = Field(default=1.0, gt=0)
    threshold: float = Field(default=90.0, gt=0, le=100)
class ForecastResponse(BaseModel):
    slope_per_hour: float
    current_estimate: float
    hours_to_threshold: Optional[float]
