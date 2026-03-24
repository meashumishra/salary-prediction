"""
Salary Prediction — Quick Predictor
====================================
Uses sklearn model to predict salary for new inputs.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import sys
sys.path.append(".")
from src.utils import encode_education


# Load and train (in production you'd save/load the model)
df = pd.read_csv("data/salary_data.csv")
education_encoded = encode_education(df)
X = np.column_stack([
    df["years_experience"].values,
    df["age"].values,
    education_encoded
])
Y = df["salary"].values

model = LinearRegression()
model.fit(X, Y)

# ============================================
# Predict for new people
# ============================================
print("=" * 55)
print("  SALARY PREDICTOR")
print("=" * 55)
print(f"\n  Education levels: 0=Bachelors, 1=Masters, 2=PhD\n")

test_cases = [
    {"years": 1, "age": 23, "education": 0, "label": "Fresh graduate (Bachelors)"},
    {"years": 3, "age": 26, "education": 1, "label": "Junior engineer (Masters)"},
    {"years": 5, "age": 29, "education": 1, "label": "Mid-level (Masters)"},
    {"years": 8, "age": 32, "education": 0, "label": "Senior (Bachelors)"},
    {"years": 10, "age": 35, "education": 2, "label": "Lead engineer (PhD)"},
    {"years": 15, "age": 42, "education": 2, "label": "Principal (PhD)"},
]

print(f"  {'Profile':<30s} | {'Predicted Salary':>16s}")
print(f"  {'-'*30} | {'-'*16}")

for case in test_cases:
    features = [[case["years"], case["age"], case["education"]]]
    salary = model.predict(features)[0]
    print(f"  {case['label']:<30s} | ${salary:>13,.0f}")

print(f"\n  Model: LinearRegression (sklearn)")
print(f"  Features: years_experience, age, education")
print(f"  Trained on: {len(df)} records")