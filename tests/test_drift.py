import numpy as np
import pandas as pd
from app.config import FEATURES
from training.drift import detect_drift
def make_frame(shift: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: rng.normal(50 + shift, 5, 1000) for c in FEATURES})
def test_same_distribution_has_no_drift():
    report = detect_drift(make_frame(seed=1), make_frame(seed=2))
    assert not any(info["drift"] for info in report.values())
def test_shifted_distribution_is_detected():
    report = detect_drift(make_frame(seed=1), make_frame(shift=10, seed=2))
    assert all(info["drift"] for info in report.values())
