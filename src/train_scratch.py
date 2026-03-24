"""
Salary Prediction — Training from Scratch
==========================================
Multi-feature linear regression using gradient descent.
No ML libraries used — only NumPy for array math.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
sys.path.append(".")
from src.utils import normalize, unnormalize, compute_cost, encode_education


def train(X, Y, lr=0.1, epochs=500, print_every=50):
    """Train a linear regression model using gradient descent.
    
    Args:
        X: normalized feature matrix (n_samples, n_features)
        Y: normalized target array (n_samples,)
        lr: learning rate
        epochs: number of training iterations
        print_every: how often to print progress
    
    Returns:
        w: learned weights
        b: learned bias
        history: list of cost values per epoch
    """
    n, num_features = X.shape
    w = np.zeros(num_features)
    b = 0.0
    history = []

    for epoch in range(epochs):
        # Forward pass
        preds = np.dot(X, w) + b

        # Cost
        cost = compute_cost(preds, Y)
        history.append(cost)

        # Gradients (chain rule)
        grad_w = (2/n) * np.dot(X.T, (preds - Y))
        grad_b = (2/n) * np.sum(preds - Y)

        # Update parameters
        w = w - lr * grad_w
        b = b - lr * grad_b

        # Early stopping
        if cost < 1e-6:
            print(f"  Converged at epoch {epoch}")
            break

        if epoch % print_every == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch:>4d} | Cost: {cost:.6f}")

    return w, b, history


# ============================================
# Main
# ============================================
if __name__ == "__main__":
    # Load data
    df = pd.read_csv("data/salary_data.csv")
    print("=" * 55)
    print("  SALARY PREDICTION — FROM SCRATCH")
    print("=" * 55)
    print(f"\n  Dataset: {df.shape[0]} records, {df.shape[1]} columns")

    # Prepare features
    education_encoded = encode_education(df)
    X_raw = np.column_stack([
        df["years_experience"].values,
        df["age"].values,
        education_encoded
    ])
    Y_raw = df["salary"].values.astype(float)

    feature_names = ["years_experience", "age", "education"]

    # Normalize
    X_norm, X_min, X_max = normalize(X_raw)
    Y_norm, Y_min, Y_max = normalize(Y_raw)

    # Train
    print(f"\n  Features: {feature_names}")
    print(f"  Training...\n")
    w, b, history = train(X_norm, Y_norm, lr=0.1, epochs=500, print_every=100)

    # Results
    print(f"\n  Learned weights:")
    for name, weight in zip(feature_names, w):
        print(f"    {name}: {weight:.4f}")
    print(f"    bias: {b:.4f}")

    # Predictions on training data
    preds_norm = np.dot(X_norm, w) + b
    preds_real = unnormalize(preds_norm, Y_min, Y_max)
    errors = preds_real - Y_raw
    mae = np.mean(np.abs(errors))
    print(f"\n  Mean Absolute Error: ${mae:,.0f}")

    # ============================================
    # Plot 1: Training curve
    # ============================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(history, color="coral", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cost (MSE)")
    ax1.set_title("Training Curve")
    ax1.grid(True, alpha=0.3)

    # ============================================
    # Plot 2: Predicted vs Actual
    # ============================================
    ax2.scatter(Y_raw, preds_real, color="teal", alpha=0.6, s=40)
    # Perfect prediction line
    min_val = min(Y_raw.min(), preds_real.min())
    max_val = max(Y_raw.max(), preds_real.max())
    ax2.plot([min_val, max_val], [min_val, max_val],
             color="coral", linewidth=1.5, linestyle="--", label="Perfect prediction")
    ax2.set_xlabel("Actual Salary ($)")
    ax2.set_ylabel("Predicted Salary ($)")
    ax2.set_title("Predicted vs Actual")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("plots/predictions.png", dpi=150, bbox_inches="tight")
    plt.show()

    # ============================================
    # Plot 3: Learning rate comparison
    # ============================================
    fig, ax = plt.subplots(figsize=(8, 5))
    learning_rates = [0.01, 0.05, 0.1, 0.5]
    lr_colors = ["blue", "teal", "coral", "red"]

    for lr, color in zip(learning_rates, lr_colors):
        _, _, hist = train(X_norm, Y_norm, lr=lr, epochs=300, print_every=9999)
        ax.plot(hist, color=color, linewidth=1.5, label=f"lr={lr}")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cost (MSE)")
    ax.set_title("Learning Rate Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 0.15)

    plt.tight_layout()
    plt.savefig("plots/lr_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()

    # Example predictions
    print(f"\n  Example predictions:")
    examples = [
        [2, 24, 0],
        [5, 28, 1],
        [10, 35, 1],
        [15, 40, 2],
    ]
    edu_labels = {0: "Bachelors", 1: "Masters", 2: "PhD"}
    for exp, age, edu in examples:
        x = np.array([exp, age, edu], dtype=float)
        x_norm = (x - X_min) / (X_max - X_min)
        pred_norm = np.dot(x_norm, w) + b
        pred_real = unnormalize(pred_norm, Y_min, Y_max)
        print(f"    {exp} yrs, age {age}, {edu_labels[edu]:>10s} → ${pred_real:,.0f}")

    print(f"\n  Plots saved to plots/")