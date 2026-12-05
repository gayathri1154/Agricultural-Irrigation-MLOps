
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def create_features(df):
    df = df.copy()

    # Feature Engineering 1
    df["rainfall_deficit"] = (
        25 - df["rainfall_forecast_mm"]
    ).clip(lower=0)

    # Feature Engineering 2
    df["heat_index"] = (
        df["temperature"] * (1 - df["humidity"] / 100)
    )

    return df


def build_preprocessor():
    numerical_features = [
        "field_area_acres",
        "soil_moisture",
        "temperature",
        "humidity",
        "rainfall_forecast_mm",
        "days_since_rain",
        "wind_speed",
        "rainfall_deficit",
        "heat_index"
    ]

    categorical_features = [
        "crop_type",
        "crop_stage"
    ]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return preprocessor


if __name__ == "__main__":

    data = pd.read_csv("data/V1/train_v1.csv")

    X = data.drop(
        columns=["irrigation_liters", "record_id", "condition"]
    )

    X = create_features(X)

    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(X)

    print("PREPROCESSING COMPLETED")
    print("Original features:", X.shape[1])
    print("Transformed features:", transformed.shape[1])
    print("Engineered features:")
    print(X[["rainfall_deficit", "heat_index"]].head())
