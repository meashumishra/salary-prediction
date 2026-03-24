import numpy as np
import pandas as pd

np.random.seed(42)

n = 50
years_exp = np.round(np.random.uniform(0.5, 15, n), 1)
age = np.round(years_exp + np.random.uniform(21, 28, n), 0).astype(int)
education = np.random.choice([0, 1, 2], n, p=[0.3, 0.5, 0.2])
# 0=Bachelors, 1=Masters, 2=PhD

base_salary = (
    25000
    + 5500 * years_exp
    + 3000 * education
    + 800 * (age - 25)
    + np.random.normal(0, 3000, n)
)
salary = np.round(np.clip(base_salary, 20000, 150000), 0).astype(int)

education_labels = {0: "Bachelors", 1: "Masters", 2: "PhD"}

df = pd.DataFrame({
    "years_experience": years_exp,
    "age": age,
    "education": [education_labels[e] for e in education],
    "salary": salary
})

df = df.sort_values("years_experience").reset_index(drop=True)
df.to_csv("data/salary_data.csv", index=False)

print(f"Dataset created: {len(df)} records")
print(f"\n{df.head(10)}")
print(f"\n{df.describe()}")