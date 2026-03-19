import pandas as pd
from sklearn.model_selection import cross_val_score
import joblib
import warnings

warnings.filterwarnings("ignore")

# Load dataset and model
df = pd.read_csv('final_health_dataset.csv')
X = df[['HR', 'SpO2', 'Temp']]
y = df['Label']

model = joblib.load('safety_model.joblib')

# Cross-Validation Evaluation
scores = cross_val_score(model, X, y, cv=5)
print(f"Cross-Validation Accuracy (5 folds): {scores.mean() * 100:.2f}%\n")

# Edge Case Extrapolation
edge_cases = {
    "Healthy Normal": [75, 98, 36.8],
    "Heavy Exercise": [140, 97, 38.0],
    "Silent Hypoxia": [80, 85, 36.5],
    "Hypothermia": [65, 95, 33.0],
    "Infection/Fever": [85, 96, 39.8],
    "Warning": [90, 95, 29.0]
}

alert_mapping = {0: "GREEN (Safe)", 1: "YELLOW (Warning)", 2: "RED (Critical)"}

print("Evaluating edge cases:")
for name, vitals in edge_cases.items():
    prediction = model.predict([vitals])[0]
    print(f"Scenario: {name:<35} | Alert: {alert_mapping[prediction]}")

