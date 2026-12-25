import joblib
import pytest
from fastapi.testclient import TestClient
from training.generate_data import generate
from training.train import train_model
@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    """Entraîne un petit modèle une seule fois pour toute la session de tests."""
    pipeline = train_model(generate(days=3))
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    joblib.dump(pipeline, path)
    return path
@pytest.fixture()
def client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    from app.main import app
    with TestClient(app) as test_client:  # déclenche le lifespan (chargement du modèle)
        yield test_client

