from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("sleep_apnea_model.pkl")
scaler = joblib.load("scaler.pkl")

FEATURES = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate"
]

CLASS_MAPPING = {
    0: "Low risk of Sleep Apnea",
    1: "High risk of Sleep Apnea"
}

@app.route("/")
def home():
    return "Sleep Apnea Prediction API is running"

@app.route("/predict", methods=["POST"])
@app.route("/predict/", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    if isinstance(data, dict):
        data = [data]

    df = pd.DataFrame(data)

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        return jsonify({"error": "Missing features", "missing_features": missing}), 400

    df_scaled = scaler.transform(df[FEATURES])

    predictions = model.predict(df_scaled)
    probabilities = model.predict_proba(df_scaled)

    response = []

    for i in range(len(predictions)):
        result = {
            "prediction": CLASS_MAPPING[predictions[i]],
            "probability": {
                "low_risk": round(float(probabilities[i][0]) * 100, 2),
                "high_risk": round(float(probabilities[i][1]) * 100, 2)
            }
        }
        response.append(result)

    if len(response) == 1:
        return jsonify(response[0])
    else:
        return jsonify(response)

if __name__ == "__main__":
    app.run(debug=True)
