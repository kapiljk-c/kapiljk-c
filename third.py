# -*- coding: utf-8 -*-
"""
Machine Learning Activity
Kapil Karki | CERI 8104 / CIVL 8126
"""

# =============================================================================
# Imports
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, ShuffleSplit, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor, LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# =============================================================================
# Color Theme
# =============================================================================
TRAIN_COLOR = "#008080"
VALID_COLOR = "#DAA520"
PRED_TRAIN = "#008080"
PRED_TEST = "#DAA520"
BASE_COLOR = "#696969"
RESIDUAL_COLOR = "#8B0000"
PERFECT_FIT = "#000000"

# =============================================================================
# Metrics Function (RMSE, MSE, MAE, MAPE)
# =============================================================================
def compute_metrics(y_true, y_pred):
    """
    Compute RMSE, MSE, MAE, and MAPE for regression models.
    Includes safe handling for division by zero in MAPE.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)

    eps = 1e-10
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100

    return rmse, mse, mae, mape

# =============================================================================
# Load and Prepare Data
# =============================================================================
np.random.seed(42)

df = pd.read_csv("neweq.csv")

ml_df = df[["latitude", "longitude", "depth", "nst", "rms", "mag"]].dropna()

X = ml_df[["latitude", "longitude", "depth", "nst", "rms"]].values
y = ml_df["mag"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================================================================
# Feature Scaling
# =============================================================================
scaler = StandardScaler()
scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =============================================================================
# Train Models
# =============================================================================

# --- SGD Regression ---
sgd_model = SGDRegressor(max_iter=5000, tol=1e-6, random_state=42)
sgd_model.fit(X_train_scaled, y_train)
y_pred_sgd = sgd_model.predict(X_test_scaled)

# --- MLP Neural Network ---
mlp_model = MLPRegressor(
    hidden_layer_sizes=(100, 100),
    activation="relu",
    solver="adam",
    max_iter=5000,
    random_state=42
)
mlp_model.fit(X_train_scaled, y_train)
y_pred_mlp = mlp_model.predict(X_test_scaled)

# --- Linear Regression ---
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)

# =============================================================================
# Full Model Metrics Summary
# =============================================================================
print("\n================ MODEL METRIC SUMMARY ================\n")

models = {
    "SGD Regression": y_pred_sgd,
    "MLP Neural Network": y_pred_mlp,
    "Linear Regression": y_pred_lr
}

for name, preds in models.items():
    rmse, mse, mae, mape = compute_metrics(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"{name}")
    print("-" * len(name))
    print(f"R² Score : {r2:.4f}")
    print(f"RMSE     : {rmse:.4f}")
    print(f"MSE      : {mse:.4f}")
    print(f"MAE      : {mae:.4f}")
    print(f"MAPE (%) : {mape:.2f}\n")

# =============================================================================
# Learning Curve Helper
# =============================================================================
def calculate_learning_scores(model, X, y, cv, train_sizes):
    sizes, train_scores, val_scores = learning_curve(
        estimator=model, X=X, y=y, cv=cv,
        scoring="r2", train_sizes=train_sizes, n_jobs=-1
    )
    return (
        sizes,
        train_scores.mean(axis=1),
        train_scores.std(axis=1),
        val_scores.mean(axis=1),
        val_scores.std(axis=1)
    )

# =============================================================================
# Learning Curve Plot Function
# =============================================================================
def plot_learning_curve(title, sizes, train_mean, train_std, val_mean, val_std):
    plt.figure(figsize=(10, 6))
    plt.title(f"{title} Learning Curve")
    plt.xlabel("Training Samples")
    plt.ylabel("R² Score")
    plt.grid(linestyle="--", alpha=0.4)

    plt.plot(sizes, train_mean, "o-", color=TRAIN_COLOR, label="Training Score")
    plt.fill_between(sizes, train_mean-train_std, train_mean+train_std,
                     alpha=0.15, color=TRAIN_COLOR)

    plt.plot(sizes, val_mean, "o-", color=VALID_COLOR, label="Validation Score")
    plt.fill_between(sizes, val_mean-val_std, val_mean+val_std,
                     alpha=0.15, color=VALID_COLOR)

    plt.legend()
    plt.show()

# =============================================================================
# Compute Learning Curves
# =============================================================================
cv = ShuffleSplit(n_splits=10, test_size=0.1, random_state=123)
train_sizes = np.linspace(0.1, 1.0, 10)

sizes_abs, sgd_tm, sgd_ts, sgd_vm, sgd_vs = calculate_learning_scores(
    sgd_model, X_train_scaled, y_train, cv, train_sizes
)
_, mlp_tm, mlp_ts, mlp_vm, mlp_vs = calculate_learning_scores(
    mlp_model, X_train_scaled, y_train, cv, train_sizes
)
_, lr_tm, lr_ts, lr_vm, lr_vs = calculate_learning_scores(
    lr_model, X_train_scaled, y_train, cv, train_sizes
)

# Plot learning curves
plot_learning_curve("SGDRegressor", sizes_abs, sgd_tm, sgd_ts, sgd_vm, sgd_vs)
plot_learning_curve("MLPRegressor", sizes_abs, mlp_tm, mlp_ts, mlp_vm, mlp_vs)
plot_learning_curve("LinearRegression", sizes_abs, lr_tm, lr_ts, lr_vm, lr_vs)

# =============================================================================
# Performance Plot Helper
# =============================================================================
def plot_performance(model_name, y_true_train, y_pred_train, train_r2,
                     y_true_test, y_pred_test, test_r2):

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"{model_name} Performance", fontsize=15)

    y_min = min(y_true_train.min(), y_true_test.min())
    y_max = max(y_true_train.max(), y_true_test.max())

    # --- Training plot ---
    ax = axes[0]
    ax.scatter(y_true_train, y_pred_train, color=PRED_TRAIN, alpha=0.6, s=20)
    ax.plot([y_min, y_max], [y_min, y_max], "--", color=PERFECT_FIT)
    ax.set_title(f"Training (R²={train_r2:.3f})")
    ax.set_xlabel("Observed")
    ax.set_ylabel("Predicted")
    ax.grid(True, linestyle="--", alpha=0.5)

    # --- Testing plot ---
    ax = axes[1]
    ax.scatter(y_true_test, y_pred_test, color=PRED_TEST, alpha=0.7, s=20)
    ax.plot([y_min, y_max], [y_min, y_max], "--", color=PERFECT_FIT)
    ax.set_title(f"Testing (R²={test_r2:.3f})")
    ax.set_xlabel("Observed")
    ax.grid(True, linestyle="--", alpha=0.5)

    # --- Residual plot ---
    ax = axes[2]
    residuals = y_true_test - y_pred_test
    ax.scatter(y_pred_test, residuals, color=RESIDUAL_COLOR, alpha=0.7, s=20)
    ax.axhline(0, color=PERFECT_FIT, linestyle="--")
    ax.set_title("Residuals")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Observed – Predicted")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# =============================================================================
# Predict on Training Set for Performance Plots
# =============================================================================
y_pred_sgd_train = sgd_model.predict(X_train_scaled)
y_pred_mlp_train = mlp_model.predict(X_train_scaled)
y_pred_lr_train = lr_model.predict(X_train_scaled)

sgd_train_r2 = r2_score(y_train, y_pred_sgd_train)
mlp_train_r2 = r2_score(y_train, y_pred_mlp_train)
lr_train_r2 = r2_score(y_train, y_pred_lr_train)

# =============================================================================
# Plot Performance for All Models
# =============================================================================
plot_performance("SGDRegressor", y_train, y_pred_sgd_train, sgd_train_r2,
                 y_test, y_pred_sgd, r2_score(y_test, y_pred_sgd))

plot_performance("LinearRegression", y_train, y_pred_lr_train, lr_train_r2,
                 y_test, y_pred_lr, r2_score(y_test, y_pred_lr))

plot_performance("MLPRegressor", y_train, y_pred_mlp_train, mlp_train_r2,
                 y_test, y_pred_mlp, r2_score(y_test, y_pred_mlp))

# =============================================================================
# Modern R² Comparison
# =============================================================================
models = ["SGD", "MLP", "Linear"]
r2_vals = [
    r2_score(y_test, y_pred_sgd),
    r2_score(y_test, y_pred_mlp),
    r2_score(y_test, y_pred_lr)
]

colors = ["#4C72B0", "#DD8452", "#55A868"]

plt.figure(figsize=(10, 6))
plt.title("Model Comparison | R² Scores", fontsize=16, pad=12)
plt.grid(axis="y", alpha=0.25, linestyle="--")

for i, (val, col) in enumerate(zip(r2_vals, colors)):
    plt.bar(i, val, width=0.6, color="black", alpha=0.15)
    plt.bar(i, val, width=0.6, color=col, edgecolor="black", linewidth=1.3)
    plt.text(i, val + 0.02, f"{val:.3f}", ha="center", fontsize=12, weight="bold")

plt.xticks(range(len(models)), models, fontsize=12)
plt.ylabel("R² Score", fontsize=13)
plt.tight_layout()
plt.show()

# =============================================================================
# Modern MSE Comparison
# =============================================================================
mse_vals = [
    mean_squared_error(y_test, y_pred_sgd),
    mean_squared_error(y_test, y_pred_mlp),
    mean_squared_error(y_test, y_pred_lr)
]

plt.figure(figsize=(10, 6))
plt.title("Model Comparison | MSE", fontsize=16, pad=12)
plt.grid(axis="y", alpha=0.25, linestyle="--")

for i, (val, col) in enumerate(zip(mse_vals, colors)):
    plt.bar(i, val, width=0.6, color="black", alpha=0.15)
    plt.bar(i, val, width=0.6, color=col, edgecolor="black", linewidth=1.3)
    plt.text(i, val + val*0.03, f"{val:.4f}", ha="center", fontsize=12, weight="bold")

plt.xticks(range(len(models)), models, fontsize=12)
plt.ylabel("Mean Squared Error", fontsize=13)
plt.tight_layout()
plt.show()


