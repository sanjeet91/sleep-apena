from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib
import pandas as pd

app = FastAPI(title="Sleep Apnea Prediction API")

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

class UserInput(BaseModel):
    Age: int
    Sleep_Duration: float
    Quality_of_Sleep: int
    Physical_Activity_Level: int
    Stress_Level: int
    Heart_Rate: int

@app.get("/")
def home():
    return {"message": "Sleep Apnea Prediction API is running"}

@app.post("/predict")
def predict(users: List[UserInput]):
    # Convert input to DataFrame
    df = pd.DataFrame([user.dict() for user in users])

    # Align column names
    df.columns = FEATURES

    # Scale input
    df_scaled = scaler.transform(df)

    # Predict
    preds = model.predict(df_scaled)
    probs = model.predict_proba(df_scaled)

    results = []

    for i in range(len(preds)):
        high_risk_prob = float(probs[i][1]) * 100

        if high_risk_prob < 30:
            risk_level = "Low risk"
        elif high_risk_prob < 70:
            risk_level = "Moderate risk"
        else:
            risk_level = "High risk"

        results.append({
            "risk_level": risk_level,
            "probability": {
                "low_risk": round(float(probs[i][0]) * 100, 2),
                "high_risk": round(high_risk_prob, 2)
            }
        })

    return results[0] if len(results) == 1 else results
