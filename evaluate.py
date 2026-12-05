
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing import create_features

os.makedirs("reports", exist_ok=True)

# Load reserved evaluation data
data = pd.read_csv("data/evaluation/evaluation_data.csv")

X = data.drop(
    columns=["irrigation_liters", "record_id", "condition"]
)

X = create_features(X)
y = data["irrigation_liters"]

results = []

for version in ["V1", "V2"]:

    model = joblib.load(f"models/{version}_model.pkl")
    predictions = model.predict(X)

    for condition in ["normal", "reduced"]:

        mask = data["condition"] == condition

        actual = y[mask]
        predicted = predictions[mask]

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

        results.append({
            "Model": version,
            "Condition": condition,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R2": round(r2, 4)
        })

comparison = pd.DataFrame(results)

comparison.to_csv(
    "reports/final_evaluation.csv", index=False
)

print("FINAL HELD-OUT EVALUATION")
print(comparison)

print("\nPRODUCTION MODEL: V2")
print("Evaluation completed successfully")
