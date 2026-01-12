import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("data/sleep_health.csv")

# Create binary target
df["sleep_apnea"] = df["Sleep Disorder"].apply(
    lambda x: 1 if x == "Sleep Apnea" else 0
)

# 🔍 VERY IMPORTANT CHECK
print("Sleep Disorder distribution:")
print(df["Sleep Disorder"].value_counts())

print("\nBinary target distribution:")
print(df["sleep_apnea"].value_counts())

# Features
features = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate"
]

X = df[features]
y = df["sleep_apnea"]

# Train-test split (STRATIFIED)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# Evaluation
y_pred = model.predict(X_test_scaled)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "sleep_apnea_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Training completed successfully")
