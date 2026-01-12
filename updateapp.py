from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and scaler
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

@app.route("/")
def home():
    return "Sleep Apnea Prediction API is running"

@app.route("/predict", methods=["POST"])
@app.route("/predict/", methods=["POST"])
def predict():
    data = request.json   # data from user

    # Convert JSON to DataFrame
    df = pd.DataFrame([data])

    # Scale
    df_scaled = scaler.transform(df[FEATURES])

    # Predict
    prediction = model.predict(df_scaled)[0]

    result = "High risk of Sleep Apnea" if prediction == 1 else "Low risk of Sleep Apnea"

    return jsonify({
        "prediction": result
    })

if __name__ == "__main__":
    app.run(debug=True)
