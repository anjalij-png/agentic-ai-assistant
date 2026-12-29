import ast
import datetime as dt
import logging
import math
import operator
import os
import subprocess
import sys
import tempfile
import textwrap
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from ddgs import DDGS

from app.core.config import get_settings
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_ALLOWED_BINOPS: dict[
    type[ast.operator],
    Callable[[float, float], float],
] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY: dict[
    type[ast.unaryop],
    Callable[[float], float],
] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Heavy drizzle",
    56: "Light freezing drizzle",
    57: "Heavy freezing drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Light snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Light rain showers",
    81: "Moderate rain showers",
    82: "Heavy rain showers",
    85: "Light snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        if isinstance(node.op, ast.Pow) and abs(_eval_node(node.right)) > 100:
            raise ValueError("Exponent too large")

        return _ALLOWED_BINOPS[type(node.op)](
            _eval_node(node.left),
            _eval_node(node.right),
        )

    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        return _ALLOWED_UNARY[type(node.op)](_eval_node(node.operand))

    raise ValueError("Only basic arithmetic expressions are allowed")


def calculator(expression: str) -> dict[str, Any]:
    """Evaluate a basic arithmetic expression without eval()."""

    if len(expression) > 300:
        raise ValueError("Expression is too long")

    result = _eval_node(ast.parse(expression, mode="eval"))

    if not math.isfinite(float(result)):
        raise ValueError("Result is not finite")

    return {
        "expression": expression,
        "result": result,
    }


def clock(timezone: str = "UTC") -> dict[str, str]:
    """Return current time in an IANA timezone."""

    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        now = dt.datetime.now(ZoneInfo(timezone))

    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {timezone}") from exc

    return {
        "timezone": timezone,
        "datetime": now.isoformat(),
    }


def execute_python(code: str) -> dict[str, Any]:
    """Run Python in a temporary subprocess with a strict timeout.

    This is not a security sandbox.
    Do not expose this endpoint publicly.
    """

    if len(code) > 10_000:
        raise ValueError("Code exceeds 10,000 characters")

    timeout = get_settings().code_execution_timeout_seconds

    with tempfile.TemporaryDirectory(prefix="groq-code-") as directory:
        path = Path(directory) / "main.py"

        path.write_text(
            textwrap.dedent(code),
            encoding="utf-8",
        )

        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
        }

        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(path)],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )

        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Code execution exceeded {timeout} seconds") from exc

        return {
            "stdout": completed.stdout[-20_000:],
            "stderr": completed.stderr[-20_000:],
            "return_code": completed.returncode,
        }


async def news(
    query: str,
    limit: int = 5,
) -> dict[str, Any]:
    """Retrieve recent news with a web search fallback."""

    import asyncio

    query = query.strip()

    if not query:
        raise ValueError("News query cannot be empty")

    if len(query) > 500:
        raise ValueError("News query is too long")

    if not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10")

    url = "https://news.google.com/rss/search"

    try:
        async with httpx.AsyncClient(
            timeout=10,
            follow_redirects=True,
        ) as client:

            response = await client.get(
                url,
                params={
                    "q": query,
                    "hl": "en-IN",
                    "gl": "IN",
                    "ceid": "IN:en",
                },
                headers={
                    "User-Agent": "Mozilla/5.0",
                },
            )

            response.raise_for_status()

        root = ET.fromstring(response.text)

        articles = [
            {
                "title": e.findtext("title", ""),
                "link": e.findtext("link", ""),
                "published": e.findtext("pubDate", ""),
            }
            for e in root.findall("./channel/item")
            if e.findtext("title") and e.findtext("link")
        ][:limit]

        if articles:
            return {
                "source": "Google News RSS",
                "query": query,
                "result_count": len(articles),
                "articles": articles,
                "warning": None,
            }

    except (httpx.HTTPError, ET.ParseError) as exc:
        logger.warning("Google News RSS failed: %s", exc)

    # Fall back to web search.
    logger.info("Using web search fallback for news")

    fallback = await asyncio.to_thread(
        web_search,
        query,
        limit,
        "in-en",
    )

    articles = [
        {
            "title": item["title"],
            "link": item["url"],
            "published": "",
            "description": item["description"],
        }
        for item in fallback["results"]
    ]

    return {
        "source": "DDGS Web Search",
        "query": query,
        "result_count": len(articles),
        "articles": articles,
        "warning": (
            "Publication dates are unverified."
            if articles
            else "No news results could be retrieved."
        ),
    }


async def weather(
    city: str,
    country_code: str = "",
) -> dict[str, Any]:
    """Retrieve current weather using Open-Meteo."""

    city = city.strip()
    country_code = country_code.strip().upper()

    if not city:
        raise ValueError("City name cannot be empty")

    if len(city) > 150:
        raise ValueError("City name is too long")

    if country_code and (
        len(country_code) != 2 or not country_code.isascii() or not country_code.isalpha()
    ):
        raise ValueError("Country code must contain two letters")

    geocoding_url = "https://geocoding-api.open-meteo.com/v1/search"

    forecast_url = "https://api.open-meteo.com/v1/forecast"

    geocoding_params: dict[str, Any] = {
        "name": city,
        "count": 10,
        "language": "en",
        "format": "json",
    }

    if country_code:
        geocoding_params["countryCode"] = country_code

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            # Step 1: Convert city name to coordinates.
            geo_response = await client.get(
                geocoding_url,
                params=geocoding_params,
            )

            geo_response.raise_for_status()

            geo_data = geo_response.json()

            locations = geo_data.get("results", [])

            if not locations:
                raise ValueError(f"Location not found: {city}")

            location = locations[0]

            latitude = location["latitude"]
            longitude = location["longitude"]

            # Step 2: Retrieve current weather.
            weather_response = await client.get(
                forecast_url,
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": (
                        "temperature_2m,"
                        "relative_humidity_2m,"
                        "apparent_temperature,"
                        "precipitation,"
                        "weather_code,"
                        "cloud_cover,"
                        "wind_speed_10m,"
                        "wind_direction_10m,"
                        "surface_pressure,"
                        "is_day"
                    ),
                    "temperature_unit": "celsius",
                    "wind_speed_unit": "kmh",
                    "precipitation_unit": "mm",
                    "timezone": "auto",
                },
            )

            weather_response.raise_for_status()

            weather_data = weather_response.json()

    except httpx.TimeoutException as exc:
        raise ValueError("Weather provider request timed out") from exc

    except httpx.HTTPError as exc:
        raise ValueError("Unable to retrieve weather from the provider") from exc

    current = weather_data.get("current", {})

    if not current:
        raise ValueError("Weather provider returned no current data")

    weather_code = current.get("weather_code")

    condition = WEATHER_CODES.get(
        weather_code,
        "Unknown weather condition",
    )

    return {
        "source": "Open-Meteo",
        "city": location.get("name", city),
        "state": location.get("admin1"),
        "country": location.get("country"),
        "country_code": location.get("country_code"),
        "latitude": latitude,
        "longitude": longitude,
        "timezone": weather_data.get("timezone"),
        "datetime": current.get("time"),
        "temperature_c": current.get("temperature_2m"),
        "feels_like_c": current.get("apparent_temperature"),
        "humidity_percent": current.get("relative_humidity_2m"),
        "condition": condition,
        "weather_code": weather_code,
        "precipitation_mm": current.get("precipitation"),
        "cloud_cover_percent": current.get("cloud_cover"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "wind_direction_degrees": current.get("wind_direction_10m"),
        "pressure_hpa": current.get("surface_pressure"),
        "is_day": current.get("is_day"),
    }

def web_search(
    query: str,
    limit: int = 5,
    region: str = "in-en",
) -> dict[str, Any]:
    """Search the internet using DDGS with fallback providers."""

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty")

    if len(query) > 500:
        raise ValueError("Search query is too long")

    if not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10")

    cleaned: list[dict[str, str]] = []
    seen: set[str] = set()

    for backend in ("brave", "yahoo", "startpage", "mojeek"):
        try:
            results = DDGS(timeout=10).text(
                query,
                region=region,
                safesearch="moderate",
                max_results=min(limit * 3, 30),
                backend=backend,
            )

            logger.info(
                "Search provider %s returned %s results",
                backend,
                len(results),
            )

        except Exception as exc:
            logger.warning(
                "Search provider %s failed: %s",
                backend,
                exc,
            )
            continue

        for item in results:
            url = (item.get("href") or "").strip()

            # Normalize Brave relative redirect URLs.
            if backend == "brave" and url.startswith("/go/v1/"):
                url = "https://search.brave.com" + url

            try:
                parsed = urlsplit(url)

                if (
                    parsed.scheme not in ("http", "https")
                    or not parsed.hostname
                    or parsed.username is not None
                    or parsed.password is not None
                    or any(char.isspace() for char in url)
                ):
                    continue

            except ValueError:
                continue

            if url in seen:
                continue

            seen.add(url)

            cleaned.append(
                {
                    "title": " ".join(
                        (item.get("title") or "").split()
                    )[:300],
                    "url": url,
                    "description": " ".join(
                        (item.get("body") or "").split()
                    )[:1000],
                }
            )

            if len(cleaned) >= limit:
                break

        if len(cleaned) >= limit:
            break

    return {
        "source": "DDGS",
        "query": query,
        "region": region,
        "result_count": len(cleaned),
        "results": cleaned,
        "warning": (
            None if cleaned
            else "No usable search results were retrieved."
        ),
    }

def build_registry():
    from app.services.image_service import generate_image
    from app.services.memory_service import memory_get, memory_set

    registry = ToolRegistry()

    # Calculator
    registry.register(
        "calculator",
        "Calculate a basic arithmetic expression.",
        {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        calculator,
    )

    # Current date and time
    registry.register(
        "clock",
        "Get the current date and time for an IANA timezone.",
        {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "default": "UTC",
                }
            },
            "additionalProperties": False,
        },
        clock,
    )

    # Python execution: local trusted use only
    registry.register(
        "python_exec",
        "Execute a short Python snippet. Only use for trusted code.",
        {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
        execute_python,
    )

    # News search
    registry.register(
        "news_search",
        "Search recent news headlines.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {
                    "type": "integer",
                    "default": 5,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        news,
    )

    # Real-time weather
    registry.register(
        "weather",
        (
            "Get current weather conditions for a city, "
            "including temperature, humidity, wind speed, "
            "precipitation and weather description. "
            "Use this tool for current weather questions."
        ),
        {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, for example Noida",
                },
                "country_code": {
                    "type": "string",
                    "description": ("Optional two-letter country code, for example IN for India"),
                    "default": "",
                },
            },
            "required": ["city"],
            "additionalProperties": False,
        },
        weather,
    )

    # Store memory
    registry.register(
        "memory_set",
        "Store a short user memory value.",
        {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "value": {"type": "string"},
            },
            "required": ["key", "value"],
            "additionalProperties": False,
        },
        memory_set,
    )

    # Retrieve memory
    registry.register(
        "memory_get",
        "Retrieve a stored user memory value.",
        {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
        memory_get,
    )

    # Image generation
    registry.register(
        "image_generate",
        "Generate an image using the configured image provider.",
        {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "size": {"type": "string"},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
        generate_image,
    )

    # Web search
    registry.register(
        "web_search",
        (
            "Search the internet for information, "
            "recent developments, facts, websites, "
            "and relevant online resources. "
            "For current information, use the current date in the query. "
            "Return search results with source URLs."
        ),
        {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query",
                },
                "limit": {
                    "type": "integer",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 10,
                },
                "region": {
                    "type": "string",
                    "default": "in-en",
                    "description": "Search region",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        web_search,
    )
    return registry
