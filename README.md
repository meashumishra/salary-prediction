# Salary Prediction using Linear Regression

A complete machine learning project that predicts salary based on years of experience, age, and education level — built both from scratch and with scikit-learn.

## Project Overview

This project demonstrates the core ML pipeline: data exploration, feature engineering, model training, evaluation, and prediction. The model is implemented twice — once from scratch using only NumPy (to demonstrate understanding of gradient descent and the chain rule), and once using scikit-learn (to demonstrate knowledge of industry tools).

## Dataset

50 employee records with the following features:

| Feature | Type | Description |
|---------|------|-------------|
| years_experience | float | Years of professional experience (0.5–15) |
| age | int | Age of the employee (21–45) |
| education | categorical | Bachelors, Masters, or PhD |
| salary | int | Annual salary in USD (target variable) |

## Results

| Metric | From Scratch | scikit-learn |
|--------|-------------|-------------|
| Mean Absolute Error | ~$2,371 | ~$2,371 |
| R² Score | ~0.9885 | ~0.9885 |

Both implementations achieve nearly identical results, confirming that the from-scratch gradient descent converges to the optimal solution.

### Key Findings

- **Years of experience** is the strongest predictor of salary (~$5,500 per year)
- **Education level** adds a significant boost (~$3,000 per level)
- **Age** has a smaller independent effect after accounting for experience

## Visualizations

### Data Exploration
![Data Exploration](plots/data_exploration.png)

### Training Curve (From Scratch)
![Training Curve](plots/predictions.png)

### Learning Rate Comparison
![LR Comparison](plots/lr_comparison.png)

## Project Structure
```
salary-prediction/
├── README.md
├── requirements.txt
├── data/
│   └── salary_data.csv
├── notebooks/
│   └── exploration.py
├── src/
│   ├── utils.py
│   ├── train_scratch.py
│   ├── train_sklearn.py
│   └── predict.py
└── plots/
    ├── data_exploration.png
    ├── predictions.png
    ├── lr_comparison.png
    └── sklearn_predictions.png
```

## How to Run
```bash
# Clone the repository
git clone https://github.com/meashumishra/salary-prediction.git
cd salary-prediction

# Create virtual environment
python3 -m venv env
source env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Explore the data
python notebooks/exploration.py

# Train from scratch
python src/train_scratch.py

# Train with sklearn
python src/train_sklearn.py

# Make predictions
python src/predict.py
```

## Technical Details

### From-Scratch Implementation
- Multi-feature linear regression using gradient descent
- Min-max normalization for stable training
- Early stopping when cost drops below threshold
- Learning rate comparison across 4 values

### Libraries Used
- **NumPy** — array operations and linear algebra
- **Pandas** — data loading and exploration
- **Matplotlib** — visualization
- **scikit-learn** — industry-standard ML library

## What I Learned

This project was built as part of my machine learning learning journey. Key concepts applied:
- The training loop: forward pass → cost → gradients → update
- The chain rule for computing gradients
- Data normalization and why it prevents gradient explosion
- The impact of learning rate on convergence
- Translating mathematical concepts into working code
