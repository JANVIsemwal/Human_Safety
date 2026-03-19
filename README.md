# 🚑 Human Safety ML Pipeline: Trekker Physiological Monitoring System

A professional-grade Machine Learning pipeline for real-time human safety monitoring using physiological data. This system processes raw multi-wavelength Photoplethysmogram (PPG) signals to extract clinical-grade vitals (Heart Rate, SpO2, Temperature) and deploys an Edge AI model to instantly categorize the user's safety state (Green, Yellow, Red).

---

## 🌟 Key Features

* **Medical-Grade Signal Processing**: Utilizes SciPy Butterworth Bandpass filters (0.8Hz - 4.0Hz) to remove motion artifacts and baseline wander from raw optical sensors.
* **Dynamic SpO2 Calibration**: Implements the professional "Ratio-of-Ratios" (Red vs. Infrared) algorithm for clinical-grade blood oxygen saturation extraction.
* **Adaptive Peak Detection**: Uses sliding window standard deviation thresholds to dynamically track active and resting heart rates.
* **Edge AI Ready**: Trains a lightweight, highly accurate Scikit-Learn Random Forest classifier optimized for low-power ARM environments (Raspberry Pi/Arduino).
* **Cross-Platform Deployment**: Model converted to ONNX format, enabling native integration directly into React Native mobile applications using `onnxruntime-react-native`.

---

## 📂 Project Structure

HumanSafetyDetection/

├── extract_vitals.py        # Core signal processing math for Heart Rate extraction
├── extract_spo2.py          # Advanced dual-channel extraction for SpO2 calibration
├── create_final_dataset.py  # Data generation engine
├── train_safety_model.py    # Random Forest training script
├── advanced_verification.py # K-Fold validation + edge case testing
├── export_onnx.py           # Convert model to ONNX format
├── app.py                   # Flask REST API server
├── full_system_test.py      # End-to-end testing
├── requirements.txt
└── README.md

---

## 🚀 Quick Start: Backend Server

### 1. Installation & Environment Setup

Ensure you have Python 3.8+ installed, then run:

pip install -r requirements.txt

---

### 2. Export the Model (ONNX)

python export_onnx.py

---

### 3. Start the Inference Server

python app.py

The server will run on:

http://0.0.0.0:5000

This allows your React Native mobile app to connect via the same Wi-Fi network.

---

## 🛠️ System Architecture

### The 4-Feature Decision Matrix

The model uses 4 specific inputs to differentiate between high heart rate from exercise vs. medical emergencies:

* **HR (Heart Rate)** → Monitors cardiovascular stress
* **SpO2 (Blood Oxygen)** → Detects altitude sickness (HAPE/HACE)
* **Temp (Body Temperature)** → Detects hypothermia or heat stroke
* **Is_Trekking (Context Flag)** → Adjusts AI thresholds based on activity

---

### Tech Stack

* AI Engine: Scikit-Learn (Random Forest) → ONNX Runtime
* Backend: Flask (Python REST API)
* Mobile Integration: React Native + ONNX

---

## 🧪 Verification & Testing

Run full system testing:

python full_system_test.py

---

### Manual API Verification

Create a file named `test_trek.json`:

{
"hr": 110,
"spo2": 97,
"temp": 37,
"is_trekking": 1
}

Then run:

curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d @test_trek.json

---

## 📊 Dataset Credit

This pipeline is built to process the Pulse Transit Time PPG Dataset from PhysioNet.

---

## ⚖️ License

MIT License — open for educational use, research, and medical hardware innovation.

---

## 🏆 Project Status

✔ Signal Processing Pipeline Complete
✔ ML Model Trained & Verified
✔ ONNX Export Successful
✔ API Deployment Ready
✔ Full System Tested

🚀 Status: PRODUCTION-READY

---

## 💡 Future Scope

* Drone-based emergency medical delivery
* Military & high-altitude applications
* Mountaineer safety systems
* Disaster management integration

---

<!-- APP INTEGRATION -->
## 📱 Mobile App Integration Guide
For the developer building the **React Native** application, follow these steps to use the AI model offline on the trekker's phone:
### 1. Install the ONNX Engine
```bash
npm install onnxruntime-react-native
2. Add the Model Asset
Place the safety_model.onnx file in your project's assets folder (e.g., ./assets/models/).

3. Running Inference (The Code)
The model expects a 1x4 Float32 Tensor as input.

javascript
import * as ort from 'onnxruntime-react-native';
// 1. Prepare your sensor data
const sensorData = Float32Array.from([heartRate, spo2, temperature, isTrekking ? 1.0 : 0.0]);
// 2. Create the ONNX Tensor (1 row, 4 columns)
const inputTensor = new ort.Tensor('float32', sensorData, [1, 4]);
// 3. Run the "Brain"
const feeds = { float_input: inputTensor };
const results = await session.run(feeds);
// 4. Map the Results
const prediction = results.label.data[0]; 
// 0: Green (Safe), 1: Yellow (Warning), 2: Red (Emergency)
4. Why this matters?
This allows the app to stay 100% Functional Offline in the deep mountains where there is no internet!