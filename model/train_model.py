# model/train_model.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

# Load the dataset
df = pd.read_csv("train.csv")

# Rename target column if needed
if "Reached.on.Time_Y.N" in df.columns:
    df.rename(columns={"Reached.on.Time_Y.N": "Reached_on_Time"}, inplace=True)

# Define features and target
target = "Reached_on_Time"
X = df.drop(columns=[target])
y = df[target]

# Convert categorical features to dummies
X_encoded = pd.get_dummies(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
os.makedirs("app", exist_ok=True)
joblib.dump(model, "app/model.pkl", protocol=4)

print("✅ Model trained and saved to app/model.pkl")
