"""
Salary Prediction — Data Exploration
=====================================
Explore the dataset, understand distributions, and identify patterns
before building any model.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/salary_data.csv")

print("=" * 55)
print("  SALARY DATA — EXPLORATION REPORT")
print("=" * 55)

print(f"\nDataset shape: {df.shape[0]} records, {df.shape[1]} features")
print(f"\nColumn types:\n{df.dtypes}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nStatistics:\n{df.describe()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# Salary by education level
print(f"\nAverage salary by education:")
for edu in ["Bachelors", "Masters", "PhD"]:
    avg = df[df["education"] == edu]["salary"].mean()
    count = len(df[df["education"] == edu])
    print(f"  {edu:>10s}: ${avg:,.0f}  ({count} people)")

# ============================================
# Plot 1: Scatter — Experience vs Salary
# ============================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

colors = {"Bachelors": "teal", "Masters": "coral", "PhD": "purple"}
for edu, color in colors.items():
    subset = df[df["education"] == edu]
    axes[0, 0].scatter(
        subset["years_experience"], subset["salary"],
        color=color, alpha=0.7, label=edu, s=40
    )
axes[0, 0].set_xlabel("Years of Experience")
axes[0, 0].set_ylabel("Salary ($)")
axes[0, 0].set_title("Experience vs Salary (by Education)")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# ============================================
# Plot 2: Scatter — Age vs Salary
# ============================================
axes[0, 1].scatter(df["age"], df["salary"], color="teal", alpha=0.6, s=40)
axes[0, 1].set_xlabel("Age")
axes[0, 1].set_ylabel("Salary ($)")
axes[0, 1].set_title("Age vs Salary")
axes[0, 1].grid(True, alpha=0.3)

# ============================================
# Plot 3: Histogram — Salary Distribution
# ============================================
axes[1, 0].hist(df["salary"], bins=15, color="teal", alpha=0.7, edgecolor="white")
axes[1, 0].set_xlabel("Salary ($)")
axes[1, 0].set_ylabel("Count")
axes[1, 0].set_title("Salary Distribution")
axes[1, 0].grid(True, alpha=0.3)

# ============================================
# Plot 4: Bar — Average Salary by Education
# ============================================
edu_order = ["Bachelors", "Masters", "PhD"]
avg_salaries = [df[df["education"] == e]["salary"].mean() for e in edu_order]
bar_colors = ["teal", "coral", "purple"]
axes[1, 1].bar(edu_order, avg_salaries, color=bar_colors, alpha=0.7)
axes[1, 1].set_xlabel("Education Level")
axes[1, 1].set_ylabel("Average Salary ($)")
axes[1, 1].set_title("Average Salary by Education")
axes[1, 1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("plots/data_exploration.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved to plots/data_exploration.png")