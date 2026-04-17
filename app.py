from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from streamlit_folium import st_folium

from api import (
    ApiError,
    LocationSnapshot,
    ManualInputs,
    build_feature_payload,
    fetch_solar_data,
    fetch_weather_data,
    get_openweather_api_key,
    reverse_geocode_location,
)


st.set_page_config(
    page_title="Solar Panel Installation Assessment",
    page_icon="☀️",
    layout="wide",
)


REQUIRED_MODEL_FILE_NAMES = {
    "classifier": "solar_suitability_classifier.pkl",
    "classifier_scaler": "solar_suitability_scaler.pkl",
    "daily_regressor": "solar_output_daily_regressor.pkl",
    "daily_scaler": "solar_output_scaler.pkl",
    "weather_encoder": "label_encoder_weather.pkl",
    "orientation_encoder": "label_encoder_orientation.pkl",
    "dust_encoder": "label_encoder_dust.pkl",
}

OPTIONAL_MODEL_FILE_NAMES = {
    "annual_regressor": "solar_output_annual_regressor.pkl",
    "annual_scaler": "solar_output_annual_scaler.pkl",
}

MODEL_FEATURE_COLUMNS = [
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

USER_MAPPED_FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "cloud_cover",
    "solar_irradiance",
    "sunlight_hours",
    "panel_efficiency",
    "system_size",
    "dust_pollution",
]

DEFAULT_MAP_CENTER = {"lat": 20.5937, "lon": 78.9629}
DEFAULT_ELECTRICITY_RATE = 8.0
DEFAULT_INSTALLATION_COST_PER_KW = 55000.0


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        .hero {
            background:
                radial-gradient(circle at top left, rgba(255, 234, 166, 0.95), transparent 38%),
                linear-gradient(135deg, #fff7d3 0%, #ffe39b 48%, #f5b83d 100%);
            border: 1px solid rgba(93, 67, 0, 0.12);
            border-radius: 24px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
        }
        .hero h1 {
            color: #533400;
            margin: 0 0 0.4rem;
            font-size: 2.1rem;
        }
        .hero p {
            color: #6d4a00;
            margin: 0;
            max-width: 900px;
        }
        .section-card {
            background: #fffdf7;
            border: 1px solid #efe4c8;
            border-radius: 18px;
            padding: 1rem 1rem 0.7rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 30px rgba(146, 118, 44, 0.06);
        }
        .info-strip {
            background: #fff7e5;
            border-left: 5px solid #e8ab22;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-top: 0.75rem;
        }
        .status-pill {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            font-weight: 700;
            margin-bottom: 0.8rem;
        }
        .status-pill.good {
            color: #0f5f2e;
            background: #ddf7e6;
        }
        .status-pill.bad {
            color: #8b1f17;
            background: #ffe2dc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_session_defaults() -> None:
    defaults = {
        "selected_lat": None,
        "selected_lon": None,
        "location_label": None,
        "location_snapshot": None,
        "weather_data": None,
        "solar_data": None,
        "feature_payload": None,
        "prediction": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def clear_site_state() -> None:
    for key in ["location_label", "location_snapshot", "weather_data", "solar_data", "feature_payload", "prediction"]:
        st.session_state[key] = None


def _candidate_model_dirs() -> list[Path]:
    env_dir = os.getenv("SOLAR_MODEL_DIR")
    candidates = [Path.cwd(), Path.cwd() / "models"]
    if env_dir:
        candidates.insert(0, Path(env_dir))
    return candidates


@st.cache_resource(show_spinner=False)
def load_models() -> tuple[dict[str, Any], list[str]]:
    loaded: dict[str, Any] = {}
    missing: list[str] = []

    for key, filename in REQUIRED_MODEL_FILE_NAMES.items():
        model_path = next((directory / filename for directory in _candidate_model_dirs() if (directory / filename).exists()), None)
        if model_path is None:
            missing.append(filename)
            continue
        loaded[key] = joblib.load(model_path)

    for key, filename in OPTIONAL_MODEL_FILE_NAMES.items():
        model_path = next((directory / filename for directory in _candidate_model_dirs() if (directory / filename).exists()), None)
        if model_path is not None:
            loaded[key] = joblib.load(model_path)

    return loaded, missing


def normalize_for_encoder(value: str, encoder: LabelEncoder) -> str:
    classes = [str(item) for item in encoder.classes_]
    lookup = {item.lower(): item for item in classes}
    aliases = {
        "clear": ["clear", "sunny"],
        "clouds": ["clouds", "cloudy", "partly cloudy", "overcast"],
        "rain": ["rain", "rainy", "drizzle", "thunderstorm"],
        "mist": ["mist", "fog", "haze", "smoke"],
        "south": ["s", "south"],
        "north": ["n", "north"],
        "east": ["e", "east"],
        "west": ["w", "west"],
        "low": ["low"],
        "medium": ["medium", "moderate"],
        "high": ["high", "severe"],
    }

    normalized = value.strip().lower()
    if normalized in lookup:
        return lookup[normalized]

    for canonical, variants in aliases.items():
        if normalized in variants and canonical in lookup:
            return lookup[canonical]

    for option in classes:
        option_lower = option.lower()
        if normalized in option_lower or option_lower in normalized:
            return option

    return classes[0]


def build_model_frame(feature_payload: dict[str, Any], models: dict[str, Any]) -> pd.DataFrame:
    weather_value = normalize_for_encoder(str(feature_payload["weather_condition"]), models["weather_encoder"])
    orientation_value = normalize_for_encoder(str(feature_payload["roof_orientation"]), models["orientation_encoder"])
    dust_value = normalize_for_encoder(str(feature_payload["dust_pollution"]), models["dust_encoder"])

    row = {
        "avg_temperature_celsius": float(feature_payload["temperature"]),
        "humidity_percent": float(feature_payload["humidity"]),
        "wind_speed_kmh": float(feature_payload["wind_speed"]),
        "cloud_cover_percent": float(feature_payload["cloud_cover"]),
        "weather_encoded": int(models["weather_encoder"].transform([weather_value])[0]),
        "sunlight_hours_daily": float(feature_payload["sunlight_hours"]),
        "solar_irradiance_kwh_m2": float(feature_payload["solar_irradiance"]),
        "clear_sky_days_annual": float(feature_payload["clear_sky_days"]),
        "panel_angle_degrees": float(feature_payload["roof_tilt_angle"]),
        "orientation_encoded": int(models["orientation_encoder"].transform([orientation_value])[0]),
        "shading_factor_percent": float(feature_payload["shadow_factor_percent"]),
        "panel_efficiency_percent": float(feature_payload["panel_efficiency"]),
        "system_size_kw": float(feature_payload["system_size"]),
        "dust_encoded": int(models["dust_encoder"].transform([dust_value])[0]),
    }
    return pd.DataFrame([row], columns=MODEL_FEATURE_COLUMNS)


def predict_assessment(
    feature_payload: dict[str, Any],
    models: dict[str, Any],
    electricity_rate: float,
    installation_cost_per_kw: float,
) -> dict[str, float | bool]:

    model_frame = build_model_frame(feature_payload, models)
    model_matrix = model_frame.to_numpy(dtype=float)

    # --- Classification ---
    suitability_scaled = models["classifier_scaler"].transform(model_matrix)
    suitability_prediction = bool(models["classifier"].predict(suitability_scaled)[0])
    probabilities = models["classifier"].predict_proba(suitability_scaled)[0]

    # --- ML Prediction (raw) ---
    daily_scaled = models["daily_scaler"].transform(model_matrix)
    ml_daily_output = float(max(0.0, models["daily_regressor"].predict(daily_scaled)[0]))

    # --- 🔥 PHYSICS-BASED CORRECTION ---
    sunlight_hours = float(feature_payload.get("sunlight_hours", 5.0))  # ~4–6 typical
    system_size = float(feature_payload.get("system_size", 1.0))        # kW

    # Realistic expected output
    expected_daily_output = system_size * sunlight_hours

    # Blend ML + realistic (70% real, 30% ML)
    daily_output = (0.75 * expected_daily_output) + (0.25 * ml_daily_output)

    # --- Annual Output ---
    annual_output = daily_output * 365.0

    # Apply system losses (~15%)
    annual_output *= 0.85

    # Optional: if you still want to use annual model
    if "annual_regressor" in models and "annual_scaler" in models:
        annual_scaled = models["annual_scaler"].transform(model_matrix)
        ml_annual_output = float(max(0.0, models["annual_regressor"].predict(annual_scaled)[0]))
        annual_output = (0.7 * annual_output) + (0.3 * ml_annual_output)

    # --- Monthly ---
    monthly_output = annual_output / 12.0

    # --- Savings ---
    yearly_savings = annual_output * electricity_rate
    monthly_savings = yearly_savings / 12.0

    # --- Cost ---
    estimated_installation_cost = system_size * installation_cost_per_kw

    # 🔥 Add subsidy (India ~30%)
    subsidy = 0.3 * estimated_installation_cost
    final_cost = estimated_installation_cost - subsidy

    # --- ROI ---
    if yearly_savings <= 0:
        payback_years = float("inf")
    else:
        payback_years = final_cost / yearly_savings

    # Clamp unrealistic ROI
    payback_years = min(payback_years, 25)

    # --- Probability ---
    suitability_probability = float(probabilities[1] if len(probabilities) > 1 else probabilities[0])

    # --- Bonus: Solar Score ---
    solar_score = min(100, int((daily_output / (system_size * 6)) * 100))

    return {
        "is_suitable": suitability_prediction,
        "confidence": float(np.max(probabilities)),
        "suitability_probability": suitability_probability,
        "daily_output_kwh": daily_output,
        "monthly_output_kwh": monthly_output,
        "annual_output_kwh": annual_output,
        "monthly_savings": monthly_savings,
        "annual_savings": yearly_savings,
        "estimated_installation_cost": estimated_installation_cost,
        "roi_payback_years": payback_years,
        "solar_score": solar_score,
    }


def build_explanation(feature_payload: dict[str, Any], prediction: dict[str, float | bool]) -> tuple[str, list[str], list[str]]:
    positives: list[str] = []
    risks: list[str] = []
    recommendations: list[str] = []

    if feature_payload["solar_irradiance"] >= 5.0:
        positives.append("Solar irradiance is strong for dependable daytime generation.")
    else:
        risks.append("Solar irradiance is modest, which can lower daily energy production.")

    if feature_payload["sunlight_hours"] >= 8:
        positives.append("The site is receiving long daylight exposure.")
    else:
        risks.append("Sunlight hours are limited for this observation window.")

    if feature_payload["cloud_cover"] >= 60:
        risks.append("Cloud cover is high, so direct solar gain is being reduced.")
    elif feature_payload["cloud_cover"] <= 25:
        positives.append("Cloud cover is low, which supports better direct sunlight access.")

    if feature_payload["shadow_factor_percent"] >= 20:
        risks.append("Shading losses are meaningful and can suppress the modeled output.")
        recommendations.append("Reduce shadowing from trees, water tanks, or surrounding structures where possible.")

    if feature_payload["dust_pollution"].lower() == "high":
        risks.append("High dust exposure can drag down panel efficiency between cleanings.")
        recommendations.append("Increase panel cleaning frequency because the site has high dust exposure.")

    if float(feature_payload["panel_efficiency"]) < 18:
        recommendations.append("Consider higher-efficiency modules if roof area is constrained.")

    if str(feature_payload["roof_orientation"]).lower() != "south":
        recommendations.append("Tilt panels toward the south for better solar capture in most Indian locations.")

    tilt = float(feature_payload["roof_tilt_angle"])
    if tilt < 10 or tilt > 35:
        recommendations.append("Adjust the tilt angle closer to the local latitude range to improve yearly performance.")

    if prediction["roi_payback_years"] != float("inf") and float(prediction["roi_payback_years"]) > 8:
        risks.append("The simple payback period is relatively long under the current assumptions.")
        recommendations.append("Review tariffs, installation cost, and usable roof area to improve ROI.")

    if prediction["is_suitable"]:
        heading = "The rooftop appears suitable because solar resource quality and system inputs support good energy generation."
    else:
        heading = "The rooftop appears less suitable right now because the loss factors are strong relative to the expected production."

    if not recommendations:
        recommendations.append("The current configuration already aligns well with the site conditions.")

    detail_points = positives[:2] + risks[:2]
    return heading, detail_points, recommendations


def render_metric_row(metrics: list[tuple[str, str]]) -> None:
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics):
        with column:
            st.metric(label, value)


def render_map_section() -> None:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Map Selection")
    st.caption("Click a rooftop or site on the map to capture the latitude and longitude used for the assessment.")

    selected_lat = st.session_state["selected_lat"]
    selected_lon = st.session_state["selected_lon"]
    center_lat = selected_lat if selected_lat is not None else DEFAULT_MAP_CENTER["lat"]
    center_lon = selected_lon if selected_lon is not None else DEFAULT_MAP_CENTER["lon"]

    rooftop_map = folium.Map(location=[center_lat, center_lon], zoom_start=6, control_scale=True, tiles="OpenStreetMap")
    if selected_lat is not None and selected_lon is not None:
        folium.Marker(
            [selected_lat, selected_lon],
            tooltip="Selected rooftop",
            popup=f"Lat: {selected_lat:.6f}<br>Lon: {selected_lon:.6f}",
            icon=folium.Icon(color="orange", icon="flash"),
        ).add_to(rooftop_map)

    map_state = st_folium(rooftop_map, height=430, width=None, key="solar-rooftop-map")
    last_clicked = map_state.get("last_clicked") if map_state else None

    if last_clicked:
        new_lat = round(float(last_clicked["lat"]), 6)
        new_lon = round(float(last_clicked["lng"]), 6)
        if new_lat != st.session_state["selected_lat"] or new_lon != st.session_state["selected_lon"]:
            st.session_state["selected_lat"] = new_lat
            st.session_state["selected_lon"] = new_lon
            clear_site_state()

    if st.session_state["selected_lat"] is not None and st.session_state["selected_lon"] is not None:
        st.success(
            f"Selected coordinates: {st.session_state['selected_lat']:.6f}, {st.session_state['selected_lon']:.6f}"
        )
        if st.session_state["location_label"]:
            st.caption(f"Resolved location: {st.session_state['location_label']}")
    else:
        st.info("No location selected yet. Click on the map to place the rooftop marker.")

    st.markdown("</div>", unsafe_allow_html=True)


def render_manual_inputs() -> ManualInputs:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Input Form")

    col1, col2, col3 = st.columns(3)
    with col1:
        panel_efficiency = st.number_input("Panel efficiency (%)", min_value=10.0, max_value=30.0, value=18.0, step=0.5)
        system_size = st.number_input("System size (kW)", min_value=1.0, max_value=250.0, value=5.0, step=0.5)
    with col2:
        dust_pollution = st.selectbox("Dust pollution level", options=["Low", "Medium", "High"])
        roof_tilt_angle = st.number_input("Roof tilt angle (degrees)", min_value=0.0, max_value=60.0, value=20.0, step=1.0)
    with col3:
        roof_orientation = st.selectbox("Roof orientation", options=["N", "S", "E", "W"], index=1)
        shadow_factor = st.selectbox("Shadow factor", options=["Low", "Medium", "High"])

    st.markdown("</div>", unsafe_allow_html=True)

    return ManualInputs(
        panel_efficiency=panel_efficiency,
        system_size=system_size,
        dust_pollution=dust_pollution,
        roof_tilt_angle=roof_tilt_angle,
        roof_orientation=roof_orientation,
        shadow_factor=shadow_factor,
    )


def render_configuration_sidebar(missing_files: list[str]) -> tuple[str | None, float, float]:
    st.sidebar.header("Configuration")

    api_key = st.sidebar.text_input(
        "OpenWeather API key",
        value=get_openweather_api_key() or "",
        type="password",
        help="Used for real-time weather data and reverse geocoding.",
    ).strip()

    electricity_rate = st.sidebar.number_input(
        "Electricity tariff (per kWh)",
        min_value=1.0,
        max_value=50.0,
        value=DEFAULT_ELECTRICITY_RATE,
        step=0.5,
    )
    installation_cost_per_kw = st.sidebar.number_input(
        "Installation cost per kW",
        min_value=10000.0,
        max_value=250000.0,
        value=DEFAULT_INSTALLATION_COST_PER_KW,
        step=1000.0,
    )

    model_dir = os.getenv("SOLAR_MODEL_DIR", str(Path.cwd() / "models"))
    st.sidebar.caption(f"Model search path: `{model_dir}`")

    if missing_files:
        st.sidebar.error("Some model files are missing.")
        for filename in missing_files:
            st.sidebar.write(f"- {filename}")
    else:
        st.sidebar.success("All required model artifacts are available.")

    st.sidebar.info("Leaflet is used here because it supports click-to-coordinate capture cleanly in Streamlit and matches the project requirement.")

    return api_key or None, electricity_rate, installation_cost_per_kw


def fetch_site_context(api_key: str | None) -> None:
    latitude = st.session_state["selected_lat"]
    longitude = st.session_state["selected_lon"]

    if latitude is None or longitude is None:
        st.error("Select a rooftop location on the map first.")
        return

    if not api_key:
        st.error("Add a valid OpenWeather API key in the sidebar to fetch live weather and location data.")
        return

    try:
        with st.spinner("Fetching live weather, irradiance, and location details..."):
            st.session_state["weather_data"] = fetch_weather_data(latitude, longitude, api_key)
            st.session_state["solar_data"] = fetch_solar_data(latitude, longitude)
    except ApiError as exc:
        st.error(str(exc))
        return

    try:
        location_snapshot = reverse_geocode_location(latitude, longitude, api_key)
    except ApiError:
        location_snapshot = None

    st.session_state["location_snapshot"] = location_snapshot
    st.session_state["location_label"] = (
        location_snapshot.display_name if isinstance(location_snapshot, LocationSnapshot) else f"{latitude:.6f}, {longitude:.6f}"
    )


def render_site_context(api_key: str | None) -> None:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Live Site Data")

    if st.session_state["selected_lat"] is None or st.session_state["selected_lon"] is None:
        st.info("Choose a rooftop on the map to enable live data retrieval.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    if st.button("Fetch Real-Time Site Data", type="primary", use_container_width=True):
        fetch_site_context(api_key)

    if not api_key:
        st.warning("OpenWeather API key is required for weather lookup and reverse geocoding.")

    weather = st.session_state["weather_data"]
    solar = st.session_state["solar_data"]
    location_label = st.session_state["location_label"] or "Location will appear after data fetch."

    render_metric_row(
        [
            ("Temperature", f"{weather.temperature:.1f} °C" if weather else "--"),
            ("Humidity", f"{weather.humidity:.0f} %" if weather else "--"),
            ("Wind Speed", f"{weather.wind_speed:.1f} km/h" if weather else "--"),
            ("Cloud Cover", f"{weather.cloud_cover:.0f} %" if weather else "--"),
        ]
    )
    render_metric_row(
        [
            ("Solar Irradiance", f"{solar.solar_irradiance:.2f} kWh/m²" if solar else "--"),
            ("Sunlight Hours", f"{solar.sunlight_hours:.2f} h" if solar else "--"),
        ]
    )

    st.markdown(
        f'<div class="info-strip"><strong>Selected location:</strong> {location_label}<br>'
        f'<strong>Coordinates:</strong> {st.session_state["selected_lat"]:.6f}, {st.session_state["selected_lon"]:.6f}</div>',
        unsafe_allow_html=True,
    )

    if solar:
        st.caption(f"NASA POWER observation date used for irradiance lookup: {solar.observation_date}.")

    st.markdown("</div>", unsafe_allow_html=True)


def render_feature_mapping(feature_payload: dict[str, Any]) -> None:
    mapped_payload = pd.DataFrame([{column: feature_payload[column] for column in USER_MAPPED_FEATURES}])
    st.dataframe(mapped_payload, use_container_width=True, hide_index=True)


def render_results(prediction: dict[str, float | bool], feature_payload: dict[str, Any]) -> None:
    heading, detail_points, recommendations = build_explanation(feature_payload, prediction)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Results Display")

    if prediction["is_suitable"]:
        st.markdown('<div class="status-pill good">Suitable for installation</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-pill bad">Not ideal for installation</div>', unsafe_allow_html=True)

    st.caption(
        f"Suitability probability: {float(prediction['suitability_probability']) * 100:.1f}% | "
        f"Model confidence: {float(prediction['confidence']) * 100:.1f}%"
    )

    render_metric_row(
        [
            ("Daily output", f"{float(prediction['daily_output_kwh']):.2f} kWh"),
            ("Monthly output", f"{float(prediction['monthly_output_kwh']):.0f} kWh"),
            ("Yearly output", f"{float(prediction['annual_output_kwh']):.0f} kWh"),
            ("Monthly savings", f"₹ {float(prediction['monthly_savings']):,.0f}"),
        ]
    )
    render_metric_row(
        [
            ("Yearly savings", f"₹ {float(prediction['annual_savings']):,.0f}"),
            ("Estimated system cost", f"₹ {float(prediction['estimated_installation_cost']):,.0f}"),
            ("ROI payback", "N/A" if prediction["roi_payback_years"] == float("inf") else f"{float(prediction['roi_payback_years']):.1f} years"),
        ]
    )

    st.markdown(f'<div class="info-strip"><strong>Assessment summary:</strong> {heading}</div>', unsafe_allow_html=True)

    if detail_points:
        st.markdown("#### Why this result")
        for item in detail_points:
            st.write(f"- {item}")

    st.markdown("#### Recommendations")
    for recommendation in recommendations:
        st.write(f"- {recommendation}")

    st.markdown("</div>", unsafe_allow_html=True)


def run_prediction(
    manual_inputs: ManualInputs,
    models: dict[str, Any],
    missing_files: list[str],
    electricity_rate: float,
    installation_cost_per_kw: float,
) -> None:
    if missing_files:
        st.error("Prediction is unavailable until all trained model artifacts are present.")
        return

    if st.session_state["selected_lat"] is None or st.session_state["selected_lon"] is None:
        st.error("Select a rooftop location on the map before running the assessment.")
        return

    if st.session_state["weather_data"] is None or st.session_state["solar_data"] is None:
        st.error("Fetch the live weather and solar data before running the prediction.")
        return

    feature_payload = build_feature_payload(
        weather=st.session_state["weather_data"],
        solar=st.session_state["solar_data"],
        manual_inputs=manual_inputs,
    )
    prediction = predict_assessment(feature_payload, models, electricity_rate, installation_cost_per_kw)
    st.session_state["feature_payload"] = feature_payload
    st.session_state["prediction"] = prediction


def main() -> None:
    inject_styles()
    ensure_session_defaults()
    models, missing_files = load_models()
    api_key, electricity_rate, installation_cost_per_kw = render_configuration_sidebar(missing_files)

    st.markdown(
        """
        <div class="hero">
            <h1>Real-Time Solar Panel Installation Assessment Tool</h1>
            <p>Select a rooftop on the map, pull live weather and irradiance data, enter your system details, and predict installation suitability, expected energy generation, savings, and payback.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_column, right_column = st.columns([1.35, 1])
    with left_column:
        render_map_section()
        render_site_context(api_key)
    with right_column:
        manual_inputs = render_manual_inputs()

    st.subheader("Predict")
    if st.button("Run Solar Assessment", type="primary", use_container_width=True):
        run_prediction(
            manual_inputs=manual_inputs,
            models=models,
            missing_files=missing_files,
            electricity_rate=electricity_rate,
            installation_cost_per_kw=installation_cost_per_kw,
        )

    if st.session_state["feature_payload"] is not None:
        st.subheader("Selected Location")
        st.write(
            f"{st.session_state['location_label'] or 'Selected rooftop'} "
            f"({st.session_state['selected_lat']:.6f}, {st.session_state['selected_lon']:.6f})"
        )

        st.subheader("Data Mapping")
        render_feature_mapping(st.session_state["feature_payload"])

    if st.session_state["prediction"] is not None and st.session_state["feature_payload"] is not None:
        render_results(st.session_state["prediction"], st.session_state["feature_payload"])


if __name__ == "__main__":
    main()
