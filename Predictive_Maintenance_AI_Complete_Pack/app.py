import json
import joblib
import numpy as np
import pandas as pd
import gradio as gr
import tensorflow as tf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Predictive_Maintenance_AI.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"
FEATURES_PATH = BASE_DIR / "feature_columns.json"
THRESHOLD_PATH = BASE_DIR / "threshold.json"

required_files = [MODEL_PATH, SCALER_PATH, FEATURES_PATH, THRESHOLD_PATH]
missing = [p.name for p in required_files if not p.exists()]
if missing:
    raise FileNotFoundError(
        "Missing model files: " + ", ".join(missing) +
        ". Run the Colab training notebook and upload all generated files."
    )

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
with open(FEATURES_PATH, "r", encoding="utf-8") as f:
    feature_columns = json.load(f)
with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
    threshold = float(json.load(f)["threshold"])

def predict_machine(machine_type, air_temperature, process_temperature,
                     rotational_speed, torque, tool_wear):
    values = [air_temperature, process_temperature, rotational_speed, torque, tool_wear]
    if any(v is None for v in values):
        return "Please enter all sensor readings.", 0.0, "Complete all fields and try again."

    row = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": float(air_temperature),
        "Process temperature [K]": float(process_temperature),
        "Rotational speed [rpm]": float(rotational_speed),
        "Torque [Nm]": float(torque),
        "Tool wear [min]": float(tool_wear)
    }])
    encoded = pd.get_dummies(row, columns=["Type"], dtype=int)
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)
    scaled = scaler.transform(encoded)
    probability = float(model.predict(scaled, verbose=0).reshape(-1)[0])
    prediction = probability >= threshold

    if prediction:
        result = "Potential machine failure detected"
        recommendation = "Arrange a maintenance inspection. This is an educational prediction, not a safety diagnosis."
    else:
        result = "No failure predicted"
        recommendation = "Continue routine monitoring and follow your maintenance schedule."

    return result, round(probability * 100, 2), recommendation

demo = gr.Interface(
    fn=predict_machine,
    inputs=[
        gr.Dropdown(choices=["L", "M", "H"], value="M", label="Machine Type"),
        gr.Number(value=300.0, label="Air Temperature (K)"),
        gr.Number(value=310.0, label="Process Temperature (K)"),
        gr.Number(value=1500, label="Rotational Speed (RPM)"),
        gr.Number(value=40.0, label="Torque (Nm)"),
        gr.Number(value=100, label="Tool Wear (min)")
    ],
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Number(label="Estimated Failure Probability (%)"),
        gr.Textbox(label="Recommendation")
    ],
    title="Predictive Maintenance AI ⚙️",
    description="Enter machine sensor readings to estimate the likelihood of a machine failure.",
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch()
