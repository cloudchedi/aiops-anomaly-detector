NORMAL = {"cpu": 35, "ram": 50, "disk": 45, "network": 200}
ANOMALY = {"cpu": 98, "ram": 50, "disk": 45, "network": 900}
def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
def test_normal_sample_is_not_anomaly(client):
    assert client.post("/predict", json=NORMAL).json()["is_anomaly"] is False
def test_extreme_sample_is_anomaly(client):
    assert client.post("/predict", json=ANOMALY).json()["is_anomaly"] is True
def test_invalid_payload_is_rejected(client):
    response = client.post("/predict", json={**NORMAL, "cpu": 150})
    assert response.status_code == 422
def test_forecast_linear_growth(client):
    values = [50 + 0.1 * i for i in range(60)]  # +0.1 point par minute = +6 points/heure
    body = client.post("/forecast", json={"metric": "disk", "values": values,
                                          "step_minutes": 1, "threshold": 90}).json()
    assert abs(body["hours_to_threshold"] - 5.68) < 0.05
def test_metrics_endpoint_exposes_counters(client):
    client.post("/predict", json=NORMAL)
    text = client.get("/metrics").text
    assert "aiops_predictions_total" in text
