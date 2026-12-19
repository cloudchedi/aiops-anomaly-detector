"""Génère un jeu de données synthétique de métriques d'infrastructure (1 point par minute)."""
from pathlib import Path

import numpy as np
import pandas as pd


def generate(days: int = 14, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 24 * 60
    timestamps = pd.date_range("2026-12-01", periods=n, freq="min")
    minutes = np.arange(n)
    daily = np.sin(2 * np.pi * minutes / (24 * 60))  # cycle jour/nuit

    cpu = 35 + 15 * daily + rng.normal(0, 3, n)
    ram = 50 + 5 * daily + minutes * 0.0004 + rng.normal(0, 1.5, n)  # fuite mémoire lente
    disk = 40 + minutes * 0.0008 + rng.normal(0, 0.2, n)  # le disque se remplit
    network = 200 + 80 * daily + rng.normal(0, 20, n)

    df = pd.DataFrame(
        {"timestamp": timestamps, "cpu": cpu, "ram": ram, "disk": disk, "network": network}
    )
    df["is_anomaly"] = 0

    # Injection de 40 incidents (pics CPU + réseau) de 3 à 15 minutes
    starts = rng.choice(n - 30, size=40, replace=False)
    for i in starts:
        length = int(rng.integers(3, 15))
        df.loc[i : i + length, "cpu"] += rng.uniform(35, 50)
        df.loc[i : i + length, "network"] += rng.uniform(300, 600)
        df.loc[i : i + length, "is_anomaly"] = 1

    df[["cpu", "ram", "disk"]] = df[["cpu", "ram", "disk"]].clip(0, 100)
    df["network"] = df["network"].clip(lower=0)
    return df


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    data = generate()
    data.to_csv("data/metrics.csv", index=False)
    print(f"{len(data)} lignes écrites dans data/metrics.csv "
          f"({data['is_anomaly'].mean():.1%} d'anomalies)")
