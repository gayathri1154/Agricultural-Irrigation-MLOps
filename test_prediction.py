
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_valid_prediction():
    payload = {
        "field_area_acres": 5,
        "crop_type": "Rice",
        "crop_stage": "Mid",
        "soil_moisture": 30,
        "temperature": 35,
        "humidity": 45,
        "rainfall_forecast_mm": 2,
        "days_since_rain": 10,
        "wind_speed": 8
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["estimated_irrigation_liters"] >= 0


def test_invalid_input():
    payload = {
        "field_area_acres": -5,
        "crop_type": "Rice",
        "crop_stage": "Mid",
        "soil_moisture": 120,
        "temperature": 35,
        "humidity": 45,
        "rainfall_forecast_mm": 2,
        "days_since_rain": 10,
        "wind_speed": 8
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
