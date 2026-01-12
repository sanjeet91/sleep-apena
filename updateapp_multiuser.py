from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("sleep_apnea_model.pkl")
scaler = joblib.load("scaler.pkl")

# Features expected by the model
FEATURES = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate"
]

# Mapping for binary prediction
CLASS_MAPPING = {
    0: "Low risk of Sleep Apnea",
    1: "High risk of Sleep Apnea"
}

@app.route("/")
def home():
    return "Sleep Apnea Prediction API is running"

@app.route("/predict", methods=["POST"])
@app.route("/predict/", methods=["POST"])
def predict():
    data = request.json

    # Convert single user dict to list for uniform processing
    if isinstance(data, dict):
        data = [data]

    try:
        df = pd.DataFrame(data)
    except Exception as e:
        return jsonify({"error": "Invalid JSON format", "details": str(e)}), 400

    # Check all required features are present
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        return jsonify({"error": "Missing features", "missing_features": missing}), 400

    # Scale features
    try:
        df_scaled = scaler.transform(df[FEATURES])
    except Exception as e:
        return jsonify({"error": "Error during scaling", "details": str(e)}), 500

    # Predict
    try:
        predictions = model.predict(df_scaled)
    except Exception as e:
        return jsonify({"error": "Error during prediction", "details": str(e)}), 500

    # Map predictions to class names
    results = [CLASS_MAPPING[p] for p in predictions]

    # Return single result if only one user
    if len(results) == 1:
        return jsonify({"prediction": results[0]})
    else:
        return jsonify({"predictions": results})

if __name__ == "__main__":
    app.run(debug=True)
