from langchain.agents import create_agent
from dotenv import load_dotenv
from rich.console import Console
import requests

load_dotenv()
console = Console()

def get_weather(lat: float, lon: float) -> str:
    """Get weather for given coordinates using Open-Meteo API."""
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
            "temperature_unit": "celsius",
        },
    )
    data = response.json()
    current = data["current"]
    return (
        f"Temperature: {current['temperature_2m']}°C, "
        f"Humidity: {current['relative_humidity_2m']}%, "
        f"Wind Speed: {current['wind_speed_10m']} km/h, "
        f"Weather Code: {current['weather_code']}"
    )

def get_city_coordinates(cityName: str) -> list[float]:
    """Get coordinates for a given city using Open-Meteo Geocoding API."""
    response = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": cityName, "count": 1},
    )
    data = response.json()
    if "results" not in data or len(data["results"]) == 0:
        return None, None
    result = data["results"][0]
    return result["latitude"], result["longitude"]


agent = create_agent(
    model="anthropic:claude-haiku-4-5",
    tools=[get_weather, get_city_coordinates],
    system_prompt="You are a helpful assistant that provides weather information." \
    " Use the get_weather tool to get the weather for a given city whose coordinates you have." \
    " Use the get_city_coordinates tool to get the coordinates for a given city name.",
)

# Run the agent
response = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather in Hydra, Algiers?"}]}
)

role_styles = {
    "human": "bold green",
    "ai": "bold blue",
    "tool": "bold yellow",
}

for message in response["messages"]:
    role = message.type
    style = role_styles.get(role, "white")
    console.print(f"{role}: ", style=style, end="")
    console.print(message.content)