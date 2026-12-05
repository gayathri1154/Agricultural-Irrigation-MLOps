
import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
import os
import json
import shutil

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from preprocessing import create_features, build_preprocessor

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

mlflow.set_experiment("Agricultural_Irrigation_Prediction")

validation_results = []


def train_model(dataset_path, version):

    data = pd.read_csv(dataset_path)

    X = data.drop(
        columns=["irrigation_liters", "record_id", "condition"]
    )

    y = data["irrigation_liters"]

    # Split training data into training and validation
    if version == "V2":
        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=data["condition"]
        )
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )

    # Feature engineering
    X_train = create_features(X_train)
    X_val = create_features(X_val)

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ])

    with mlflow.start_run(run_name=version):

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        val_mae = mean_absolute_error(y_val, predictions)

        mlflow.log_param("dataset_version", version)
        mlflow.log_param("model", "RandomForestRegressor")
        mlflow.log_metric("validation_MAE", val_mae)

        mlflow.sklearn.log_model(
            model,
            name="irrigation_model",
            registered_model_name="IrrigationModel",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree"
            ]
        )

    joblib.dump(model, f"models/{version}_model.pkl")

    validation_results.append({
        "Model": version,
        "Validation_MAE": round(val_mae, 2)
    })

    print(version, "trained successfully")
    print("Validation MAE:", round(val_mae, 2))


if __name__ == "__main__":

    train_model("data/V1/train_v1.csv", "V1")
    train_model("data/V2/train_v2.csv", "V2")

    results = pd.DataFrame(validation_results)

    results.to_csv(
        "reports/validation_results.csv", index=False
    )

    # Select production model using validation MAE
    best_model = results.loc[
        results["Validation_MAE"].idxmin(), "Model"
    ]

    shutil.copy(
        f"models/{best_model}_model.pkl",
        "models/production_model.pkl"
    )

    with open("reports/production_selection.json", "w") as f:
        json.dump({"production_model": best_model}, f, indent=4)

    print("\nVALIDATION COMPARISON")
    print(results)

    print("\nSelected production model:", best_model)
    print("PRODUCTION MODEL SAVED SUCCESSFULLY")
