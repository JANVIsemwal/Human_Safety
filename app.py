from flask import Flask, request, jsonify
import onnxruntime as ort
import numpy as np

app = Flask(__name__)

# Load the universal ONNX model
MODEL_PATH = 'safety_model.onnx'
try:
    session = ort.InferenceSession(MODEL_PATH)
    print(f"ONNX Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading ONNX model: {e}")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Extract features (Float32 is required by ONNX)
        hr = float(data.get('hr'))
        spo2 = float(data.get('spo2'))
        temp = float(data.get('temp'))
        is_trekking = float(data.get('is_trekking'))

        # Prepare input for ONNX (Must be a 2D numpy array)
        input_data = np.array([[hr, spo2, temp, is_trekking]], dtype=np.float32)
        
        # Run prediction
        input_name = session.get_inputs()[0].name
        prediction_result = session.run(None, {input_name: input_data})
        
        # Scikit-learn ONNX conversion returns [Labels] at index 0
        prediction = int(prediction_result[0][0])
        
        mapping = {0: "GREEN (Safe)", 1: "YELLOW (Warning)", 2: "RED (Emergency)"}

        return jsonify({
            "status": "success",
            "prediction": prediction,
            "label": mapping[prediction],
            "vitals": {"hr": hr, "spo2": spo2, "temp": temp, "is_trekking": is_trekking}
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
