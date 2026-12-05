
import pandas as pd
import numpy as np
import os

np.random.seed(42)

os.makedirs("data/V1", exist_ok=True)
os.makedirs("data/V2", exist_ok=True)
os.makedirs("data/evaluation", exist_ok=True)

def generate_records(n, condition, start_id):
    records = []

    crop_types = ["Rice", "Wheat", "Cotton", "Maize"]
    crop_coefficients = {
        "Rice": 1.2,
        "Wheat": 0.9,
        "Cotton": 1.1,
        "Maize": 1.0
    }

    for i in range(n):
        crop = np.random.choice(crop_types)
        area = np.random.uniform(1, 10)
        crop_stage = np.random.choice(
            ["Initial", "Development", "Mid", "Late"]
        )

        temperature = np.random.uniform(22, 40)
        humidity = np.random.uniform(30, 85)
        wind_speed = np.random.uniform(2, 20)

        if condition == "normal":
            rainfall = np.random.uniform(5, 25)
            soil_moisture = np.random.uniform(45, 80)
            days_since_rain = np.random.randint(1, 5)
        else:
            rainfall = np.random.uniform(0, 5)
            soil_moisture = np.random.uniform(10, 40)
            days_since_rain = np.random.randint(6, 15)

        stage_factor = {
            "Initial": 0.7,
            "Development": 0.9,
            "Mid": 1.2,
            "Late": 0.8
        }[crop_stage]

        crop_factor = crop_coefficients[crop]

        # Irrigation demand calculation
        water_requirement = (
            area * 1000 * crop_factor * stage_factor
            + temperature * 80
            + days_since_rain * 120
            - soil_moisture * 25
            - rainfall * 35
            + wind_speed * 15
            - humidity * 5
            + np.random.normal(0, 150)
        )

        water_requirement = max(0, water_requirement)

        records.append({
            "record_id": f"R{start_id + i:04d}",
            "field_area_acres": round(area, 2),
            "crop_type": crop,
            "crop_stage": crop_stage,
            "soil_moisture": round(soil_moisture, 2),
            "temperature": round(temperature, 2),
            "humidity": round(humidity, 2),
            "rainfall_forecast_mm": round(rainfall, 2),
            "days_since_rain": days_since_rain,
            "wind_speed": round(wind_speed, 2),
            "condition": condition,
            "irrigation_liters": round(water_requirement, 2)
        })

    return pd.DataFrame(records)


# Generate V1: 250 normal rainfall records
v1 = generate_records(250, "normal", 1)

# Generate 100 additional reduced-rainfall records
reduced = generate_records(100, "reduced", 251)

# Evaluation records: 20 from each condition
eval_normal = v1.iloc[:20].copy()
eval_reduced = reduced.iloc[:20].copy()

evaluation = pd.concat(
    [eval_normal, eval_reduced],
    ignore_index=True
)

# Remove evaluation records before model fitting
train_v1 = v1.iloc[20:].copy()

train_v2 = pd.concat(
    [v1.iloc[20:], reduced.iloc[20:]],
    ignore_index=True
)

# V2 contains all V1 records plus 100 new records
v2 = pd.concat([v1, reduced], ignore_index=True)

# Save datasets
v1.to_csv("data/V1/irrigation_v1.csv", index=False)
v2.to_csv("data/V2/irrigation_v2.csv", index=False)

evaluation.to_csv(
    "data/evaluation/evaluation_data.csv", index=False
)

train_v1.to_csv("data/V1/train_v1.csv", index=False)
train_v2.to_csv("data/V2/train_v2.csv", index=False)

print("DATA GENERATION COMPLETED")
print("--------------------------------")
print("V1 total records:", len(v1))
print("V2 total records:", len(v2))
print("Evaluation records:", len(evaluation))
print("V1 training records:", len(train_v1))
print("V2 training records:", len(train_v2))
print("--------------------------------")
print("\nEvaluation condition distribution:")
print(evaluation["condition"].value_counts())

print("\nV1 dataset preview:")
print(v1.head())
