
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.metrics import classification_report

BASE = Path(__file__).resolve().parent

# Load test dataset
test = pd.read_parquet(BASE / "test.parquet")

# Load selected features
with open(BASE / "features.json", "r") as f:
    features = json.load(f)

# Load trained XGBoost model
model = joblib.load(
    BASE / "xgb_default_CICIDS2017_output.joblib"
)

# Prepare testing data
X_test = test[features]
y_test = test["Label_binary"]

# Generate predictions
y_pred = model.predict(X_test)

# Overall binary classification results
print("\nOverall Classification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Benign", "Attack"]
))

# Retain original attack labels
results = pd.DataFrame({
    "Attack Class": test["Label"].values,
    "Actual": y_test.values,
    "Predicted": y_pred
})

# Select attack traffic
attacks = results[results["Actual"] == 1]

# Calculate detection rate per attack class
summary = attacks.groupby("Attack Class").agg(
    Support=("Predicted", "size"),
    Detected=("Predicted", "sum")
).reset_index()

summary["Missed"] = (
    summary["Support"] - summary["Detected"]
)

summary["Recall"] = (
    summary["Detected"] / summary["Support"]
)

summary["Detection Rate (%)"] = (
    summary["Recall"] * 100
).round(4)

# Display results
print("\nPer-Class Detection Results:")
print(summary.to_string(index=False))

# Export results
summary.to_csv(
    BASE / "per_class_detection.csv",
    index=False
)

print("\nResults saved to per_class_detection.csv")
