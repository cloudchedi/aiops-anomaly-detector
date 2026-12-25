"""Prévision de saturation : régression linéaire sur l'historique d'une ressource."""
import numpy as np
def hours_to_threshold(values, step_minutes: float = 1.0, threshold: float = 90.0) -> dict:
    y = np.asarray(values, dtype=float)
    if len(y) < 10:
        raise ValueError("Au moins 10 points sont nécessaires pour une prévision.")
    x = np.arange(len(y)) * step_minutes / 60.0  # temps en heures
    slope, intercept = np.polyfit(x, y, 1)
    current = float(slope * x[-1] + intercept)
    if slope <= 1e-9:  # stable ou en baisse : pas de saturation prévue
        hours = None
    elif current >= threshold:
        hours = 0.0
    else:
        hours = float((threshold - current) / slope)
    return {"slope_per_hour": float(slope), "current_estimate": current,
            "hours_to_threshold": hours}
