"""Détection de dérive des données (data drift) : référence d'entraînement vs mesures réelles."""
import os
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import ks_2samp
from app.config import FEATURES
def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Test de Kolmogorov-Smirnov par variable : p-value < alpha => distribution différente."""
    report = {}
    for column in FEATURES:
        statistic, p_value = ks_2samp(reference[column], current[column])
        report[column] = {"ks_stat": float(statistic), "p_value": float(p_value),
                          "drift": bool(p_value < alpha)}
    return report
def save_evidently_report(reference: pd.DataFrame, current: pd.DataFrame, path: Path) -> bool:
    """Rapport HTML détaillé avec Evidently (optionnel, version 0.4.x)."""
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        print("Evidently non installé : rapport HTML ignoré.")
        return False
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference[FEATURES], current_data=current[FEATURES])
    path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(path))
    return True
def main() -> int:
    reference = pd.read_csv(os.getenv("REFERENCE_CSV", "data/metrics.csv"))
    current = pd.read_csv(os.getenv("LIVE_CSV", "live/live_metrics.csv"))
    if len(current) < 50:
        print(f"Pas assez de mesures réelles ({len(current)} < 50).")
        return 0
    report = detect_drift(reference, current)
    for column, info in report.items():
        flag = "DERIVE" if info["drift"] else "ok"
        print(f"{column:8s} KS={info['ks_stat']:.3f} p={info['p_value']:.4f}  {flag}")
    save_evidently_report(reference, current, Path("reports/drift_report.html"))
    share = sum(info["drift"] for info in report.values()) / len(report)
    print(f"Part de variables en dérive : {share:.0%}")
    return 1 if share >= 0.5 else 0
if __name__ == "__main__":
    sys.exit(main())
