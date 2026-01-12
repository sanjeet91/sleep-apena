import joblib
import pandas as pd

# Load model and scaler
model = joblib.load("sleep_apnea_model.pkl")
scaler = joblib.load("scaler.pkl")

# Create input with feature names
new_person = pd.DataFrame([{
    "Age": 55,
    "Sleep Duration": 5.5,
    "Quality of Sleep": 4,
    "Physical Activity Level": 30,
    "Stress Level": 8,
    "Heart Rate": 78
}])

# Scale
new_person_scaled = scaler.transform(new_person)

# Predict
prediction = model.predict(new_person_scaled)

if prediction[0] == 1:
    print("High risk of Sleep Apnea")
else:
    print("Low risk of Sleep Apnea")
