"""
Utility functions for the Salary Prediction project.
Shared across training scripts and prediction.
"""

import numpy as np


def normalize(data):
    """Normalize data to 0-1 range.
    
    Args:
        data: numpy array of values
    
    Returns:
        normalized: scaled values between 0 and 1
        d_min: minimum value (needed for un-normalizing)
        d_max: maximum value (needed for un-normalizing)
    """
    d_min = data.min(axis=0)
    d_max = data.max(axis=0)
    normalized = (data - d_min) / (d_max - d_min)
    return normalized, d_min, d_max


def unnormalize(normalized_value, d_min, d_max):
    """Convert normalized prediction back to real scale."""
    return normalized_value * (d_max - d_min) + d_min


def compute_cost(predictions, actuals):
    """Mean Squared Error."""
    return np.mean((predictions - actuals) ** 2)


def encode_education(df):
    """Convert education labels to numbers.
    
    Bachelors=0, Masters=1, PhD=2
    """
    mapping = {"Bachelors": 0, "Masters": 1, "PhD": 2}
    return df["education"].map(mapping).values.astype(float)