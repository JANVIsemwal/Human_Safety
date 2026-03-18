# Human Safety ML Pipeline

A professional-grade Machine Learning pipeline for real-time human safety monitoring using physiological data. This system processes raw multi-wavelength Photoplethysmogram (PPG) signals to extract clinical-grade vitals (Heart Rate, SpO2, Temperature) and deploys an Edge AI model to instantly categorize the user's safety state (Green, Yellow, Red).

## Key Features
*   **Medical-Grade Signal Processing**: Utilizes SciPy Butterworth Bandpass filters (0.8Hz - 4.0Hz) to remove motion artifacts and baseline wander from raw optical sensors.
*   **Dynamic SpO2 Calibration**: Implements the professional "Ratio-of-Ratios" (Red vs. Infrared) algorithm for clinical-grade blood oxygen saturation extraction.
*   **Adaptive Peak Detection**: Uses sliding window standard deviation thresholds to dynamically track active and resting heart rates.
*   **Edge AI Ready**: Trains a lightweight, highly accurate Scikit-Learn Random Forest classifier optimized for low-power ARM environments (Raspberry Pi/Arduino).
*   **Cross-Platform Deployment**: Includes built-in support for converting the model to **ONNX** format, enabling native integration directly into React Native mobile applications using `onnxruntime-react-native`.

## Project Structure
The pipeline is designed to mirror enterprise ML Ops architecture, moving from raw data extraction to model deployment:

1.  `extract_vitals.py`: Demonstrates the core signal processing math needed to extract Heart Rate (BPM) from raw infrared PPG waves.
2.  `extract_spo2.py`: Demonstrates the advanced dual-channel extraction needed for SpO2 calibration.
3.  `create_final_dataset.py`: The data generation engine. Processes 8+ minutes of raw sensor data using 10-second sliding windows to generate a heavily populated, balanced training dataset.
4.  `train_safety_model.py`: The training engine. Performs professional Train/Test splits, fits the Random Forest model, outputs a Classification Report, and exports `safety_model.joblib`.
5.  `advanced_verification.py`: The validation engine. Proves model robustness using K-Fold Cross Validation and tests critical medical edge cases (e.g., Silent Hypoxia, Severe Fever).
6.  `test_model.py`: A lightweight simulation script acting as the final inference engine.
7.  `export_onnx.py`: Converts the `.joblib` model into a universal `.onnx` file for Mobile App integration.

## Installation & Usage
This project requires Python 3.8+ and standard data science libraries.

**1. Install Dependencies:**
```bash
pip install pandas numpy scipy scikit-learn joblib skl2onnx onnx
```

**2. Generate the Dataset:**
*Make sure you have downloaded `s1_sit.csv` and `s1_run.csv` from the PhysioNet dataset.*
```bash
python create_final_dataset.py
```

**3. Train the Model:**
```bash
python train_safety_model.py
```

**4. Run Verifications:**
```bash
python advanced_verification.py
python test_model.py
```

**5. Export for React Native (Mobile):**
```bash
python export_onnx.py
```

## Dataset Crediting
This pipeline is built to process the [Pulse Transit Time PPG Dataset](https://physionet.org/content/pulse-transit-time-ppg/1.1.0/) from PhysioNet. 

## License
MIT License. Open for educational and medical hardware research.
