

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load dataset
data = pd.read_csv("rainfall_data.csv")

# Input features
X = data[["Rainfall", "Temperature", "Humidity"]]

# Target variable
y = data["FloodRisk"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1, 2]
)

# Classification Report
report = classification_report(
    y_test,
    predictions,
    labels=[0, 1, 2],
    target_names=["Low", "Moderate", "High"],
    output_dict=True,
    zero_division=0
)

# Save trained model
joblib.dump(model, "flood_model.pkl")

# Save evaluation metrics
metrics = {
    "accuracy": accuracy,
    "confusion_matrix": cm,
    "classification_report": report
}

joblib.dump(metrics, "model_metrics.pkl")

# Display results
print("Model Training Completed!")
print("Model Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1, 2],
    target_names=["Low", "Moderate", "High"],
    zero_division=0
))

print("Model and evaluation metrics saved successfully!")
