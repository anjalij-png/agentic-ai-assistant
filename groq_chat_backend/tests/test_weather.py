from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.tools.builtin import build_registry, weather

GEO_DATA: dict[str, Any] = {
    "results": [
        {
            "name": "Noida",
            "latitude": 28.58,
            "longitude": 77.33,
            "admin1": "Uttar Pradesh",
            "country": "India",
            "country_code": "IN",
        }
    ]
}

WEATHER_DATA = {
    "timezone": "Asia/Kolkata",
    "current": {
        "time": "2026-12-14T17:15",
        "temperature_2m": 16.4,
        "apparent_temperature": 14.3,
        "relative_humidity_2m": 52,
        "weather_code": 0,
        "precipitation": 0,
        "cloud_cover": 0,
        "wind_speed_10m": 8.1,
        "wind_direction_10m": 301,
        "surface_pressure": 990.9,
        "is_day": 1,
    },
}


def mock_response(data, status_code=200):
    return httpx.Response(
        status_code,
        json=data,
        request=httpx.Request(
            "GET",
            "https://api.open-meteo.com",
        ),
    )


@pytest.mark.asyncio
async def test_weather_success():
    with patch("app.tools.builtin.httpx.AsyncClient") as mock_client:
        client = mock_client.return_value.__aenter__.return_value

        client.get = AsyncMock(
            side_effect=[
                mock_response(GEO_DATA),
                mock_response(WEATHER_DATA),
            ]
        )

        result = await weather("Noida", "IN")

        assert result["city"] == "Noida"
        assert result["country"] == "India"
        assert result["temperature_c"] == 16.4
        assert result["humidity_percent"] == 52
        assert result["condition"] == "Clear sky"
        assert result["source"] == "Open-Meteo"
        assert client.get.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("city", ["", " ", "   "])
async def test_empty_city_rejected(city):
    with pytest.raises(ValueError, match="City name cannot be empty"):
        await weather(city)


@pytest.mark.asyncio
async def test_city_length_limit():
    with pytest.raises(ValueError, match="City name is too long"):
        await weather("A" * 151)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "country_code",
    ["IND", "1N", "I", "123"],
)
async def test_invalid_country_code(country_code):
    with pytest.raises(ValueError, match="Country code"):
        await weather("Noida", country_code)


@pytest.mark.asyncio
async def test_location_not_found():
    with patch("app.tools.builtin.httpx.AsyncClient") as mock_client:
        client = mock_client.return_value.__aenter__.return_value

        client.get = AsyncMock(return_value=mock_response({"results": []}))

        with pytest.raises(ValueError, match="Location not found"):
            await weather("UnknownCity")


@pytest.mark.asyncio
async def test_weather_api_failure():
    with patch("app.tools.builtin.httpx.AsyncClient") as mock_client:
        client = mock_client.return_value.__aenter__.return_value

        client.get = AsyncMock(
            side_effect=[
                mock_response(GEO_DATA),
                mock_response({}, status_code=503),
            ]
        )

        with pytest.raises(
            ValueError,
            match="Unable to retrieve weather",
        ):
            await weather("Noida", "IN")


@pytest.mark.asyncio
async def test_weather_timeout():
    with patch("app.tools.builtin.httpx.AsyncClient") as mock_client:
        client = mock_client.return_value.__aenter__.return_value

        client.get = AsyncMock(side_effect=httpx.ReadTimeout("Request timed out"))

        with pytest.raises(ValueError, match="timed out"):
            await weather("Noida", "IN")


@pytest.mark.asyncio
async def test_missing_current_weather():
    with patch("app.tools.builtin.httpx.AsyncClient") as mock_client:
        client = mock_client.return_value.__aenter__.return_value

        client.get = AsyncMock(
            side_effect=[
                mock_response(GEO_DATA),
                mock_response({"current": {}}),
            ]
        )

        with pytest.raises(
            ValueError,
            match="no current data",
        ):
            await weather("Noida", "IN")


@pytest.mark.asyncio
async def test_unknown_weather_code():
    data: dict[str, Any] = deepcopy(WEATHER_DATA)
    data["current"]["weather_code"] = 999

    with patch("app.tools.builtin.httpx.AsyncClient") as mock_client:
        client = mock_client.return_value.__aenter__.return_value

        client.get = AsyncMock(
            side_effect=[
                mock_response(GEO_DATA),
                mock_response(data),
            ]
        )

        result = await weather("Noida", "IN")

        assert result["condition"] == "Unknown weather condition"


@pytest.mark.asyncio
async def test_weather_registry_execution():
    registry = build_registry()

    with patch("app.tools.builtin.httpx.AsyncClient") as mock_client:
        client = mock_client.return_value.__aenter__.return_value

        client.get = AsyncMock(
            side_effect=[
                mock_response(GEO_DATA),
                mock_response(WEATHER_DATA),
            ]
        )

        result = await registry.execute(
            "weather",
            {
                "city": "Noida",
                "country_code": "IN",
            },
        )

        assert result["city"] == "Noida"
        assert result["temperature_c"] == 16.4


def test_weather_tool_registered():
    registry = build_registry()

    assert "weather" in registry.names()
