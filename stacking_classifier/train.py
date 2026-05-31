import pandas as pd
import pickle
import os
import os

print("Current Folder:", os.getcwd())
print("Files:", os.listdir())

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    StackingRegressor
)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data/insurance.csv")

# Encode categorical columns
encoders = {}

for col in ["sex", "smoker", "region"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Features and Target
X = df.drop("charges", axis=1)
y = df["charges"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Base Models
base_models = [
    (
        "rf",
        RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    ),
    (
        "gb",
        GradientBoostingRegressor(
            random_state=42
        )
    )
]

# Stacking Regressor
model = StackingRegressor(
    estimators=base_models,
    final_estimator=LinearRegression(),
    cv=5
)

# Train
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, pred))

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
with open("models/stacking_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save encoders
with open("models/encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

print("Model Saved Successfully")