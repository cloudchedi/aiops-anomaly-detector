"""Entraîne l'Isolation Forest, l'évalue, le sauvegarde (joblib) et trace l'essai dans MLflow."""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import FEATURES

DEFAULT_MODEL_PATH = os.getenv("MODEL_PATH", "models/isolation_forest.joblib")


def train_model(df: pd.DataFrame, contamination: float = 0.02,
                n_estimators: int = 200, seed: int = 42) -> Pipeline:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=n_estimators, contamination=contamination,
                                    random_state=seed, n_jobs=-1)),
    ])
    pipeline.fit(df[FEATURES])
    return pipeline


def evaluate(pipeline: Pipeline, df: pd.DataFrame) -> dict:
    y_pred = (pipeline.predict(df[FEATURES]) == -1).astype(int)  # -1 = anomalie
    y_true = df["is_anomaly"]
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def log_to_mlflow(params: dict, metrics: dict, model_file: Path) -> None:
    try:
        import mlflow
    except ImportError:
        print("MLflow non installé : suivi d'expérience ignoré.")
        return
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("aiops-anomaly-detector")
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(model_file))
    print("Essai enregistré dans MLflow.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/metrics.csv")
    parser.add_argument("--output", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--contamination", type=float, default=0.02)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--min-f1", type=float, default=float(os.getenv("MIN_F1", "0.5")))
    args = parser.parse_args()

    model_path = Path(args.output)
    metrics_path = model_path.with_name("metrics.json")

    df = pd.read_csv(args.data)
    pipeline = train_model(df, args.contamination, args.n_estimators)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if "is_anomaly" not in df.columns:
        # Données réelles sans étiquettes : pas de F1 possible, on sauvegarde simplement.
        joblib.dump(pipeline, model_path)
        print(f"Données non étiquetées : modèle sauvegardé sans évaluation ({model_path})")
        return 0

    metrics = evaluate(pipeline, df)
    print("Métriques :", json.dumps(metrics, indent=2))

    # Garde-fou qualité : on refuse un modèle trop mauvais
    if metrics["f1"] < args.min_f1:
        print(f"ECHEC : F1 {metrics['f1']:.3f} < seuil {args.min_f1}")
        return 1

    # Promotion : on ne remplace le modèle que s'il est au moins aussi bon que l'actuel
    if metrics_path.exists():
        previous = json.loads(metrics_path.read_text())["f1"]
        if metrics["f1"] < previous:
            print(f"Modèle non promu : F1 {metrics['f1']:.3f} < actuel {previous:.3f}")
            return 0

    joblib.dump(pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics))
    print(f"Modèle sauvegardé dans {model_path}")
    log_to_mlflow({"contamination": args.contamination, "n_estimators": args.n_estimators},
                  metrics, model_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
