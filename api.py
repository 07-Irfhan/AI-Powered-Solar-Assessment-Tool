from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import requests


OPENWEATHER_WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_REVERSE_GEOCODE_URL = "https://api.openweathermap.org/geo/1.0/reverse"
NASA_POWER_BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
REQUEST_TIMEOUT_SECONDS = 45


class ApiError(RuntimeError):
    """Raised when a remote API request cannot be completed successfully."""


@dataclass(slots=True)
class WeatherSnapshot:
    temperature: float
    humidity: float
    wind_speed: float
    cloud_cover: float
    weather_condition: str

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(slots=True)
class SolarSnapshot:
    solar_irradiance: float
    sunlight_hours: float
    observation_date: str

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(slots=True)
class ManualInputs:
    panel_efficiency: float
    system_size: float
    dust_pollution: str
    roof_tilt_angle: float
    roof_orientation: str
    shadow_factor: str

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(slots=True)
class LocationSnapshot:
    display_name: str
    area: str | None = None
    state: str | None = None
    country: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


def get_openweather_api_key(explicit_key: str | None = None) -> str | None:
    api_key = explicit_key or os.getenv("OPENWEATHER_API_KEY")
    return api_key.strip() if api_key else None


def _request_json(url: str, params: dict[str, Any]) -> Any:
    try:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = ""
        try:
            payload = response.json()
            if isinstance(payload, dict):
                detail = str(payload.get("message", ""))
        except ValueError:
            detail = response.text[:200]
        raise ApiError(f"API request failed ({response.status_code}): {detail or exc}") from exc
    except requests.RequestException as exc:
        raise ApiError(f"Network error while calling remote API: {exc}") from exc

    try:
        return response.json()
    except ValueError as exc:
        raise ApiError("Remote API returned an invalid JSON response.") from exc


def fetch_weather_data(latitude: float, longitude: float, api_key: str) -> WeatherSnapshot:
    payload = _request_json(
        OPENWEATHER_WEATHER_URL,
        {
            "lat": latitude,
            "lon": longitude,
            "appid": api_key,
            "units": "metric",
        },
    )

    try:
        return WeatherSnapshot(
            temperature=float(payload["main"]["temp"]),
            humidity=float(payload["main"]["humidity"]),
            wind_speed=float(payload["wind"].get("speed", 0.0) * 3.6),
            cloud_cover=float(payload["clouds"].get("all", 0.0)),
            weather_condition=str(payload["weather"][0]["main"]),
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ApiError("Unexpected weather response format from OpenWeather.") from exc


def reverse_geocode_location(latitude: float, longitude: float, api_key: str | None) -> LocationSnapshot | None:
    if not api_key:
        return None

    payload = _request_json(
        OPENWEATHER_REVERSE_GEOCODE_URL,
        {
            "lat": latitude,
            "lon": longitude,
            "limit": 1,
            "appid": api_key,
        },
    )

    if not isinstance(payload, list) or not payload:
        return None

    location = payload[0]
    name = location.get("name")
    state = location.get("state")
    country = location.get("country")
    parts = [part for part in [name, state, country] if part]

    return LocationSnapshot(
        display_name=", ".join(parts) if parts else f"{latitude:.6f}, {longitude:.6f}",
        area=name,
        state=state,
        country=country,
    )


def _nasa_date_candidates():
    base_date = datetime.now(timezone.utc).date() - timedelta(days=6)
    return [(base_date - timedelta(days=i)).strftime("%Y%m%d") for i in range(7)]


def fetch_solar_data(latitude: float, longitude: float) -> SolarSnapshot:
    last_error: Exception | None = None

    for date_value in _nasa_date_candidates():
        try:
            start_date = date_value
            end_date = (
                datetime.strptime(date_value, "%Y%m%d") + timedelta(days=1)
            ).strftime("%Y%m%d")

            payload = _request_json(
                NASA_POWER_BASE_URL,
                {
                    "parameters": "ALLSKY_SFC_SW_DWN",
                    "community": "RE",
                    "latitude": latitude,
                    "longitude": longitude,
                    "start": start_date,
                    "end": end_date,
                    "format": "JSON",
                },
            )

            parameters = payload.get("properties", {}).get("parameter", {})
            values = parameters.get("ALLSKY_SFC_SW_DWN", {})

            # 🔥 FIX: safely extract value
            if values:
                irradiance_value = list(values.values())[0]
            else:
                irradiance_value = 5.0  # fallback

            # Handle invalid values
            if irradiance_value in (-999.0, None):
                irradiance_value = 5.0

            # Convert to sunlight hours
            sunlight_hours = float(irradiance_value)

            return SolarSnapshot(
                solar_irradiance=float(irradiance_value),
                sunlight_hours=round(sunlight_hours, 2),
                observation_date=date_value,
            )

        except (KeyError, TypeError, ValueError, ApiError) as exc:
            last_error = exc
            continue

    # 🔥 FINAL fallback (VERY IMPORTANT)
    return SolarSnapshot(
        solar_irradiance=5.0,
        sunlight_hours=5.0,
        observation_date="fallback",
    )

def estimate_clear_sky_days(cloud_cover: float) -> int:
    bounded_cover = min(max(cloud_cover, 0.0), 100.0)
    return int(round((100.0 - bounded_cover) / 100.0 * 365))


def map_shadow_factor_to_percent(shadow_factor: str) -> float:
    lookup = {
        "low": 5.0,
        "medium": 15.0,
        "high": 30.0,
    }
    return lookup.get(shadow_factor.strip().lower(), 15.0)


def normalize_orientation(orientation: str) -> str:
    lookup = {
        "n": "North",
        "north": "North",
        "s": "South",
        "south": "South",
        "e": "East",
        "east": "East",
        "w": "West",
        "west": "West",
    }
    return lookup.get(orientation.strip().lower(), orientation.strip().title())


def normalize_dust_level(dust_level: str) -> str:
    normalized = dust_level.strip().lower()
    if normalized in {"low", "medium", "high"}:
        return normalized.title()
    return dust_level.strip().title()


def build_feature_payload(
    weather: WeatherSnapshot,
    solar: SolarSnapshot,
    manual_inputs: ManualInputs,
) -> dict[str, Any]:
    return {
        "temperature": weather.temperature,
        "humidity": weather.humidity,
        "wind_speed": weather.wind_speed,
        "cloud_cover": weather.cloud_cover,
        "solar_irradiance": solar.solar_irradiance,
        "sunlight_hours": solar.sunlight_hours,
        "panel_efficiency": manual_inputs.panel_efficiency,
        "system_size": manual_inputs.system_size,
        "dust_pollution": normalize_dust_level(manual_inputs.dust_pollution),
        "roof_tilt_angle": manual_inputs.roof_tilt_angle,
        "roof_orientation": normalize_orientation(manual_inputs.roof_orientation),
        "shadow_factor": manual_inputs.shadow_factor.strip().title(),
        "shadow_factor_percent": map_shadow_factor_to_percent(manual_inputs.shadow_factor),
        "clear_sky_days": estimate_clear_sky_days(weather.cloud_cover),
        "weather_condition": weather.weather_condition,
    }
