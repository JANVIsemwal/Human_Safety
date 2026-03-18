import joblib
import warnings

warnings.filterwarnings("ignore")

try:
    model = joblib.load('safety_model.joblib')
except FileNotFoundError:
    print("Error: Model file 'safety_model.joblib' not found.")
    exit()

alert_mapping = {
    0: "GREEN (Safe/Resting)", 
    1: "YELLOW (Warning/Active)", 
    2: "RED (Critical/Emergency)"
}

test_scenarios = {
    "Healthy Normal": [72, 99, 36.5],
    "Active": [135, 96, 37.5],
    "Hypoxia": [90, 85, 36.5],
    "Fever": [160, 97, 40.0],
    "Cardiac Event": [185, 82, 38.0]
}

print("Running inference engine sweeps...\n")
for name, vitals in test_scenarios.items():
    prediction = model.predict([vitals])[0]
    print(f"Scenario: {name:<15} | HR: {vitals[0]:<3} SpO2: {vitals[1]:<2}% Temp: {vitals[2]}C -> Alert: {alert_mapping[prediction]}")

