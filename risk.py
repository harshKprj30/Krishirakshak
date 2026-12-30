import requests

def forecast(lat, lon):
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
        "latitude": lat, "longitude": lon, "forecast_days": 3, "hourly": "temperature_2m,relative_humidity_2m"})
    r.raise_for_status()
    return r.json()["hourly"]

def level(h):
    """Simple rule of thumb for fungal risk: count humid, mild hours. Not field validated."""
    n = sum(rh >= 90 and 10 <= t <= 28 for t, rh in zip(h["temperature_2m"], h["relative_humidity_2m"]))
    return ("HIGH" if n >= 24 else "MEDIUM" if n >= 10 else "LOW"), n
