"""
Salary Prediction — Using scikit-learn
=======================================
Same problem, same data, professional ML library.
Comparison with the from-scratch implementation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import sys
sys.path.append(".")
from src.utils import encode_education


# Load data
df = pd.read_csv("data/salary_data.csv")

print("=" * 55)
print("  SALARY PREDICTION — SKLEARN")
print("=" * 55)

# Prepare features
education_encoded = encode_education(df)
X = np.column_stack([
    df["years_experience"].values,
    df["age"].values,
    education_encoded
])
Y = df["salary"].values

feature_names = ["years_experience", "age", "education"]

# Train — just 2 lines!
model = LinearRegression()
model.fit(X, Y)

# Results
print(f"\n  Learned coefficients:")
for name, coef in zip(feature_names, model.coef_):
    print(f"    {name}: {coef:,.2f}")
print(f"    intercept: {model.intercept_:,.2f}")

# Predictions
predictions = model.predict(X)
mae = mean_absolute_error(Y, predictions)
r2 = r2_score(Y, predictions)

print(f"\n  Mean Absolute Error: ${mae:,.0f}")
print(f"  R² Score: {r2:.4f}")
print(f"  (R²=1.0 is perfect, R²=0.0 is useless)")

# Interpret coefficients
print(f"\n  What the model learned:")
print(f"    Each year of experience adds ${model.coef_[0]:,.0f} to salary")
print(f"    Each year of age adds ${model.coef_[1]:,.0f} to salary")
print(f"    Each education level adds ${model.coef_[2]:,.0f} to salary")

# Example predictions
print(f"\n  Example predictions:")
examples = [
    [2, 24, 0, "Bachelors"],
    [5, 28, 1, "Masters"],
    [10, 35, 1, "Masters"],
    [15, 40, 2, "PhD"],
]
for exp, age, edu, edu_name in examples:
    pred = model.predict([[exp, age, edu]])[0]
    print(f"    {exp} yrs, age {age}, {edu_name:>10s} → ${pred:,.0f}")

# Plot: Predicted vs Actual
plt.figure(figsize=(7, 5))
plt.scatter(Y, predictions, color="teal", alpha=0.6, s=40)
min_val = min(Y.min(), predictions.min())
max_val = max(Y.max(), predictions.max())
plt.plot([min_val, max_val], [min_val, max_val],
         color="coral", linewidth=1.5, linestyle="--", label="Perfect prediction")
plt.xlabel("Actual Salary ($)")
plt.ylabel("Predicted Salary ($)")
plt.title("sklearn — Predicted vs Actual")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/sklearn_predictions.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"\n  Plot saved to plots/sklearn_predictions.png")
