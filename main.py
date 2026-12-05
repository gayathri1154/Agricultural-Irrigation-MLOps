
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib

from src.preprocessing import create_features

app = FastAPI(title="Agricultural Irrigation Prediction API")

model = joblib.load("models/production_model.pkl")


class IrrigationInput(BaseModel):
    field_area_acres: float = Field(gt=0)
    crop_type: str
    crop_stage: str
    soil_moisture: float = Field(ge=0, le=100)
    temperature: float
    humidity: float = Field(ge=0, le=100)
    rainfall_forecast_mm: float = Field(ge=0)
    days_since_rain: int = Field(ge=0)
    wind_speed: float = Field(ge=0)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "V2"
    }


@app.post("/predict")
def predict(data: IrrigationInput):

    try:
        input_data = pd.DataFrame([data.model_dump()])

        input_data = create_features(input_data)

        prediction = model.predict(input_data)[0]

        return {
            "estimated_irrigation_liters": round(
                max(0, float(prediction)), 2
            ),
            "model_version": "V2",
            "unit": "litres"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
