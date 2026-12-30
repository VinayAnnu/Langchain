
import json
from urllib.parse import urlencode
from urllib.request import urlopen
from mcp.server import MCPServer

mcp = MCPServer("OpenMeteoWeather")


def fetch_json(url: str) -> dict:
    # Call a public API and decode its JSON response.
    with urlopen(url, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


@mcp.tool()
def get_weather(city: str) -> dict:
    """Get current weather for a city using the free Open-Meteo API."""

    # First, convert the city name into latitude and longitude.
    geo_query = urlencode({
        "name": city, "count": 1, "language": "en", "format": "json"
    })
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?{geo_query}"
    geo_results = fetch_json(geo_url).get("results", [])

    if not geo_results:
        return {"error": f"City not found: {city}"}

    place = geo_results[0]

    # Then, fetch current weather for the returned coordinates.
    weather_query = urlencode({
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m",
    })
    weather_url = f"https://api.open-meteo.com/v1/forecast?{weather_query}"
    weather = fetch_json(weather_url)

    # Return only the fields useful to the language model.
    return {
        "city": place["name"],
        "country": place.get("country"),
        "current_weather": weather.get("current", {}),
    }


if __name__ == "__main__":
    # Start MCP over stdio. Do not print to stdout.
    mcp.run()
