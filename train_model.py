
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Loading dataset...")

df = pd.read_csv("dataset/network_traffic.csv", low_memory=False)

df.columns = df.columns.str.strip()

df["Label"] = df["Label"].astype(str).str.strip()

df = df[df["Label"].isin(["BENIGN", "DDoS"])].copy()

print("Dataset loaded:", len(df), "records")

y = df["Label"].map({"BENIGN": 0, "DDoS": 1})

X = df.drop(columns=["Label"])

X = X.select_dtypes(include=[np.number])

X = X.replace([np.inf, -np.inf], np.nan)

X = X.dropna(axis=1, how="all")

features = X.columns.tolist()

print("Number of features:", len(features))

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training AI model...")

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["BENIGN", "DDoS"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

joblib.dump({
    "model": model,
    "features": features
}, "cybersecurity_model.pkl")

print("\nAI MODEL TRAINED SUCCESSFULLY!")
print("Model saved as cybersecurity_model.pkl")
