import joblib
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

def main():
    model_path = 'safety_model.joblib'
    output_path = 'safety_model.onnx'

    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Error: Could not find {model_path}")
        return

    # Define the input type (3 features: HR, SpO2, Temp as floats)
    initial_type = [('float_input', FloatTensorType([None, 3]))]

    # Convert the scikit-learn model to ONNX format
    print(f"Converting {model_path} to ONNX format...")
    onx = convert_sklearn(model, initial_types=initial_type)

    # Save the ONNX model
    with open(output_path, "wb") as f:
        f.write(onx.SerializeToString())

    print(f"Model successfully exported to {output_path}")
    print("This file can now be used in React Native via 'onnxruntime-react-native'")

if __name__ == "__main__":
    main()
