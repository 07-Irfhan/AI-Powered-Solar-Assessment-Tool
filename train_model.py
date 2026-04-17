from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


FEATURE_COLUMNS = [
    "avg_temperature_celsius",
    "humidity_percent",
    "wind_speed_kmh",
    "cloud_cover_percent",
    "weather_encoded",
    "sunlight_hours_daily",
    "solar_irradiance_kwh_m2",
    "clear_sky_days_annual",
    "panel_angle_degrees",
    "orientation_encoded",
    "shading_factor_percent",
    "panel_efficiency_percent",
    "system_size_kw",
    "dust_encoded",
]


@dataclass(slots=True)
class TrainingArtifacts:
    classifier: RandomForestClassifier
    classifier_scaler: StandardScaler
    daily_regressor: RandomForestRegressor
    daily_scaler: StandardScaler
    annual_regressor: RandomForestRegressor | None
    annual_scaler: StandardScaler | None
    weather_encoder: LabelEncoder
    orientation_encoder: LabelEncoder
    dust_encoder: LabelEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train solar suitability and output prediction models.")
    parser.add_argument(
        "--data",
        default="solar_panel_dataset.csv",
        help="Path to the CSV dataset used for training.",
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory where trained model artifacts will be saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows reserved for evaluation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible splits and models.",
    )
    return parser.parse_args()


def validate_dataset(df: pd.DataFrame) -> None:
    required_columns = {
        "avg_temperature_celsius",
        "humidity_percent",
        "wind_speed_kmh",
        "cloud_cover_percent",
        "weather_condition",
        "sunlight_hours_daily",
        "solar_irradiance_kwh_m2",
        "clear_sky_days_annual",
        "panel_angle_degrees",
        "panel_orientation",
        "shading_factor_percent",
        "panel_efficiency_percent",
        "system_size_kw",
        "dust_pollution_level",
        "is_suitable",
        "expected_output_kwh_daily",
    }
    missing = sorted(required_columns - set(df.columns))
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Dataset is missing required columns: {missing_text}")


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.dropna(subset=[
        "avg_temperature_celsius",
        "humidity_percent",
        "wind_speed_kmh",
        "cloud_cover_percent",
        "weather_condition",
        "sunlight_hours_daily",
        "solar_irradiance_kwh_m2",
        "clear_sky_days_annual",
        "panel_angle_degrees",
        "panel_orientation",
        "shading_factor_percent",
        "panel_efficiency_percent",
        "system_size_kw",
        "dust_pollution_level",
        "is_suitable",
        "expected_output_kwh_daily",
    ]).copy()

    if "expected_output_kwh_annual" not in cleaned.columns:
        cleaned["expected_output_kwh_annual"] = cleaned["expected_output_kwh_daily"] * 365.0

    cleaned["weather_condition"] = cleaned["weather_condition"].astype(str).str.strip()
    cleaned["panel_orientation"] = cleaned["panel_orientation"].astype(str).str.strip()
    cleaned["dust_pollution_level"] = cleaned["dust_pollution_level"].astype(str).str.strip()
    cleaned["is_suitable"] = cleaned["is_suitable"].astype(int)
    return cleaned


def fit_label_encoder(series: pd.Series) -> LabelEncoder:
    encoder = LabelEncoder()
    encoder.fit(series.astype(str))
    return encoder


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder, LabelEncoder, LabelEncoder]:
    weather_encoder = fit_label_encoder(df["weather_condition"])
    orientation_encoder = fit_label_encoder(df["panel_orientation"])
    dust_encoder = fit_label_encoder(df["dust_pollution_level"])

    model_df = df.copy()
    model_df["weather_encoded"] = weather_encoder.transform(model_df["weather_condition"].astype(str))
    model_df["orientation_encoded"] = orientation_encoder.transform(model_df["panel_orientation"].astype(str))
    model_df["dust_encoded"] = dust_encoder.transform(model_df["dust_pollution_level"].astype(str))

    return model_df[FEATURE_COLUMNS], weather_encoder, orientation_encoder, dust_encoder


def train_classifier(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[RandomForestClassifier, StandardScaler, dict[str, float]]:
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_train_scaled, y_train)

    predictions = model.predict(x_test_scaled)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
    }
    return model, scaler, metrics


def train_regressor(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[RandomForestRegressor, StandardScaler, dict[str, float]]:
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_train_scaled, y_train)

    predictions = model.predict(x_test_scaled)
    metrics = {
        "rmse": mean_squared_error(y_test, predictions) ** 0.5,
        "r2": r2_score(y_test, predictions),
    }
    return model, scaler, metrics


def save_artifacts(artifacts: TrainingArtifacts, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifacts.classifier, output_dir / "solar_suitability_classifier.pkl")
    joblib.dump(artifacts.classifier_scaler, output_dir / "solar_suitability_scaler.pkl")
    joblib.dump(artifacts.daily_regressor, output_dir / "solar_output_daily_regressor.pkl")
    joblib.dump(artifacts.daily_scaler, output_dir / "solar_output_scaler.pkl")
    joblib.dump(artifacts.weather_encoder, output_dir / "label_encoder_weather.pkl")
    joblib.dump(artifacts.orientation_encoder, output_dir / "label_encoder_orientation.pkl")
    joblib.dump(artifacts.dust_encoder, output_dir / "label_encoder_dust.pkl")

    if artifacts.annual_regressor is not None and artifacts.annual_scaler is not None:
        joblib.dump(artifacts.annual_regressor, output_dir / "solar_output_annual_regressor.pkl")
        joblib.dump(artifacts.annual_scaler, output_dir / "solar_output_annual_scaler.pkl")


def print_metrics(
    classifier_metrics: dict[str, float],
    daily_metrics: dict[str, float],
    annual_metrics: dict[str, float] | None,
    output_dir: Path,
) -> None:
    print("Training completed successfully.")
    print(f"Artifacts saved in: {output_dir.resolve()}")
    print(f"Classifier accuracy: {classifier_metrics['accuracy']:.4f}")
    print(f"Daily output RMSE: {daily_metrics['rmse']:.4f}")
    print(f"Daily output R2: {daily_metrics['r2']:.4f}")
    if annual_metrics:
        print(f"Annual output RMSE: {annual_metrics['rmse']:.4f}")
        print(f"Annual output R2: {annual_metrics['r2']:.4f}")


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    output_dir = Path(args.output_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    validate_dataset(df)
    df = clean_dataset(df)

    features, weather_encoder, orientation_encoder, dust_encoder = prepare_features(df)

    classifier, classifier_scaler, classifier_metrics = train_classifier(
        features=features,
        target=df["is_suitable"],
        test_size=args.test_size,
        random_state=args.random_state,
    )
    daily_regressor, daily_scaler, daily_metrics = train_regressor(
        features=features,
        target=df["expected_output_kwh_daily"],
        test_size=args.test_size,
        random_state=args.random_state,
    )

    annual_regressor = None
    annual_scaler = None
    annual_metrics = None
    if "expected_output_kwh_annual" in df.columns:
        annual_regressor, annual_scaler, annual_metrics = train_regressor(
            features=features,
            target=df["expected_output_kwh_annual"],
            test_size=args.test_size,
            random_state=args.random_state,
        )

    artifacts = TrainingArtifacts(
        classifier=classifier,
        classifier_scaler=classifier_scaler,
        daily_regressor=daily_regressor,
        daily_scaler=daily_scaler,
        annual_regressor=annual_regressor,
        annual_scaler=annual_scaler,
        weather_encoder=weather_encoder,
        orientation_encoder=orientation_encoder,
        dust_encoder=dust_encoder,
    )
    save_artifacts(artifacts, output_dir)
    print_metrics(classifier_metrics, daily_metrics, annual_metrics, output_dir)


if __name__ == "__main__":
    main()
