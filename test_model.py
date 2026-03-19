import joblib
import warnings

warnings.filterwarnings("ignore")

try:
    model = joblib.load('safety_model.joblib')
except FileNotFoundError:
    print("Error: Model file 'safety_model.joblib' not found.")
    exit()

alert_mapping = {
    0: "GREEN (Safe/Trekking)", 
    1: "YELLOW (Warning/Struggling)", 
    2: "RED (Critical/Emergency)"
}

test_scenarios = {
    "Normal Sitting": [72, 99, 36.5, 0],
    "Normal Running": [125, 96, 28.5, 0], 
    "Trekking Pace": [125, 96, 37.5, 1],
    "Trekking Hard": [145, 90, 38.0, 1],
    "Trekking Danger": [170, 85, 39.0, 1],
    # --- New tests specifically checking SpO2 and Extreme Temp ---
    "Low Oxygen (HR 125)": [125, 75, 37.0, 1],
    "Extreme Temp (125C)": [125, 95, 125.0, 1]
}

print("Running Context-Aware Inference Engine...\n")
for name, inputs in test_scenarios.items():
    hr, spo2, temp, is_trekking = inputs
    prediction = model.predict([[hr, spo2, temp, is_trekking]])[0]
    trek_str = "YES" if is_trekking == 1 else "NO"
    print(f"Scenario: {name:<18} | Trekking: {trek_str:<3} | HR: {hr:<3} SpO2: {spo2:<2}% Temp: {temp}C -> Alert: {alert_mapping[prediction]}")

