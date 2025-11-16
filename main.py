from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
import pickle
from tensorflow.keras.models import load_model

# ==============================================
# Load Model + Scaler + Label Encoder
# ==============================================
model = load_model("risk_model.keras")
scaler = joblib.load("scaler.pkl")

with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# ==============================================
# FastAPI App
# ==============================================
app = FastAPI()

# ==============================================
# Input Schema
# ==============================================
class Vitals(BaseModel):
    heart_rate: float
    respiratory_rate: float
    body_temperature: float
    oxygen_saturation: float
    systolic_bp: float
    diastolic_bp: float
    derived_hrv: float
    derived_pulse_pressure: float
    derived_bmi: float
    derived_map: float


# ==============================================
# Suggestion Dictionaries
# ==============================================
explanations = {
    "Normal": "Vital signs appear stable and within healthy ranges.",
    "Low Alert": "Minor abnormalities detected. Some vitals are slightly outside ideal range.",
    "Moderate Alert": "Several vitals are moderately abnormal, indicating emerging health concerns.",
    "High Alert": "Multiple vital signs indicate significant physiological stress.",
    "Critical": "Severely abnormal vitals detected. Immediate medical action is required."
}

recommended_actions = {
    "Normal": "Maintain normal routine and stay hydrated.",
    "Low Alert": "Take rest and avoid heavy physical workload.",
    "Moderate Alert": "Monitor symptoms closely and consider medical advice.",
    "High Alert": "Seek urgent medical evaluation.",
    "Critical": "Contact emergency services immediately."
}

lifestyle_suggestions = {
    "Normal": "Continue balanced diet, adequate sleep, and regular exercise.",
    "Low Alert": "Improve sleep patterns and reduce stress.",
    "Moderate Alert": "Adopt a healthy diet and avoid stimulants.",
    "High Alert": "Avoid physical exertion and stay indoors.",
    "Critical": "Do not self-medicate; remain still and calm."
}

monitoring_suggestions = {
    "Normal": "Recheck vitals in a few hours.",
    "Low Alert": "Recheck vitals after 30 minutes.",
    "Moderate Alert": "Monitor vitals every 15 minutes.",
    "High Alert": "Continuous monitoring recommended.",
    "Critical": "Do not delay — keep vitals monitored while seeking help."
}

alert_messages = {
    "Normal": "No immediate health risk detected.",
    "Low Alert": "Low-level health alert triggered.",
    "Moderate Alert": "Moderate alert — attention recommended.",
    "High Alert": "High alert — risk of medical emergency.",
    "Critical": "CRITICAL ALERT — emergency condition detected!"
}

escalation_advice = {
    "Normal": "No escalation needed.",
    "Low Alert": "If symptoms worsen, contact a doctor.",
    "Moderate Alert": "Schedule a medical consultation soon.",
    "High Alert": "Visit a hospital or urgent care center now.",
    "Critical": "Call emergency services immediately (e.g., 108/911)."
}


# ==============================================
# Prediction Route With Explanations
# ==============================================
@app.post("/predict")
def predict(data: Vitals):

    input_values = [
        data.heart_rate,
        data.respiratory_rate,
        data.body_temperature,
        data.oxygen_saturation,
        data.systolic_bp,
        data.diastolic_bp,
        data.derived_hrv,
        data.derived_pulse_pressure,
        data.derived_bmi,
        data.derived_map
    ]

    # Scale input
    X_scaled = scaler.transform([input_values])

    # Predict
    probs = model.predict(X_scaled)[0]
    class_idx = int(np.argmax(probs))
    risk_label = label_encoder.inverse_transform([class_idx])[0]
    confidence = float(probs[class_idx])

    # Build full response
    return {
        "risk_label": risk_label,
        "risk_probability": confidence,
        "probabilities": probs.tolist(),
        "Explanation": explanations[risk_label],
        "Recommended_Action": recommended_actions[risk_label],
        "Lifestyle_Suggestion": lifestyle_suggestions[risk_label],
        "Monitoring_Suggestion": monitoring_suggestions[risk_label],
        "Alert_Message": alert_messages[risk_label],
        "Escalation_Advice": escalation_advice[risk_label],
        "input_used": input_values
    }
