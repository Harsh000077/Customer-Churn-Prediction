import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import warnings
warnings.filterwarnings("ignore")

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv("data/churn.csv")

print("\n📊 Dataset Shape:", df.shape)
print(df.head())

# =========================
# 2. CLEAN DATA
# =========================
df = df.dropna()
df = df.drop_duplicates()

# =========================
# 3. FIX TARGET COLUMN
# =========================
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

print("\n📌 Class Distribution:")
print(df["Churn"].value_counts())

# Safety check
if df["Churn"].nunique() < 2:
    raise ValueError("❌ Dataset error: Churn has only one class!")

# =========================
# 4. ENCODE CATEGORICAL FEATURES
# =========================
le = LabelEncoder()

for col in df.select_dtypes(include=['object']).columns:
    if col != "Churn":
        df[col] = le.fit_transform(df[col].astype(str))

# =========================
# 5. SPLIT DATA
# =========================
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n📌 Train distribution:")
print(y_train.value_counts())

print("\n📌 Test distribution:")
print(y_test.value_counts())

# =========================
# 6. FEATURE SCALING
# =========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 7. MODEL TRAINING
# =========================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# =========================
# 8. PREDICTION
# =========================
y_pred = model.predict(X_test)

# =========================
# 9. EVALUATION
# =========================
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))

print("\n📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# =========================
# 10. FEATURE IMPORTANCE
# =========================
import matplotlib.pyplot as plt

importance = model.feature_importances_

plt.figure(figsize=(10,5))
plt.bar(X.columns, importance)
plt.xticks(rotation=45)
plt.title("Feature Importance - Customer Churn")
plt.tight_layout()
plt.show()

# =========================
# 11. SAVE MODEL (IMPORTANT)
# =========================
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/churn_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\n✅ Model saved successfully in /models folder")