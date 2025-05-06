import os
import joblib
import pandas as pd

# Path to the saved model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

# Safe check to ensure model file exists
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

# Load the model
model = joblib.load(MODEL_PATH)

# Function to make a prediction
def predict(input_data: dict) -> int:
    df = pd.DataFrame([input_data])
    prediction = model.predict(df)
    return int(prediction[0])
