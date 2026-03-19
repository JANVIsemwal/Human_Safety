import requests
import json

# Define the scenarios we want to test
scenarios = [
    {"name": "Resting at Home",   "hr": 72,  "spo2": 99, "temp": 36.5, "is_trekking": 0},
    {"name": "Normal Trekking",   "hr": 125, "spo2": 96, "temp": 37.5, "is_trekking": 1},
    {"name": "Heavy Exercise",    "hr": 125, "spo2": 96, "temp": 28.5, "is_trekking": 0}, # Running base
    {"name": "Altitude Sickness", "hr": 130, "spo2": 82, "temp": 37.0, "is_trekking": 1}, # DANGER!
    {"name": "Heat Stroke",       "hr": 165, "spo2": 95, "temp": 41.5, "is_trekking": 1}, # DANGER!
    {"name": "Silent Hypoxia",    "hr": 75,  "spo2": 80, "temp": 36.5, "is_trekking": 0}  # DANGER!
]

url = "http://127.0.0.1:5000/predict"

print("--- AI SYSTEM STRESS TEST ---")
for s in scenarios:
    name = s.pop("name") # Remove name to leave only the 4 inputs for the AI
    response = requests.post(url, json=s)
    result = response.json()
    
    # Format the print so it looks like a Dashboard
    trek_str = "YES" if s["is_trekking"] == 1 else "NO"
    print(f"Scenario: {name:<20} | Trekking: {trek_str:<3} | Alert: {result['label']}")

print("-" * 30)
