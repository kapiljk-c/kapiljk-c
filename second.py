# #Activity 9
#Machine learning 
# CERI 8104/CIVL 8126 Data Analysis in Geophysics
#University of Memphis
#Kapil Karki
#FAll2025
#==============================================================================
# PART-II: Training, Prediction, and Performance Evaluation
# =============================================================================
import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import SGDRegressor # linear model using SGD
from sklearn.neural_network import MLPRegressor # neural network regressor
from sklearn.metrics import mean_squared_error, r2_score # evaluation metrics
from sklearn.model_selection import ShuffleSplit, learning_curve

# =============================================================================
# 1. Load train/test datasets
# =============================================================================
np.random.seed(42)
X_train = np.load('X_train.npy') # predictor variables for training
y_train = np.load('y_train.npy') # target variable for training
X_test = np.load('X_test.npy') # predictor variables for testing
y_test = np.load('y_test.npy') # target variable for testing

print("--- Data loaded successfully ---")

# =============================================================================
# 2. Train Models (SGDRegressor + MLPRegressor)
# =============================================================================
# ---- SGDRegressor (Linear Regression with Stochastic Gradient Descent)
sgd_model = SGDRegressor(
max_iter=5000, # maximum training iterations
tol=1e-6, # stopping tolerance
random_state=42
)
print("\n--- Training SGDRegressor ---")

sgd_model.fit(X_train, y_train) # train model
y_pred_sgd = sgd_model.predict(X_test) # predict on test data
# ---- MLPRegressor (Neural Network with 2 hidden layers)
mlp_model = MLPRegressor(
hidden_layer_sizes=(100, 100), # two hidden layers, 100 neurons each
max_iter=5000, # allow many iterations to converge
activation='relu', # activation function
solver='adam', # optimizer
random_state=42
)
print("--- Training MLPRegressor ---")
mlp_model.fit(X_train, y_train) # train neural network
y_pred_mlp = mlp_model.predict(X_test) # predict on test data
# =============================================================================
# 3. Compute Residuals (Error = Predicted - Actual)
# =============================================================================
print('\nSGDRegressor:')
residuals_sgd = y_pred_sgd - y_test # residuals for SGD model
p5_sgd = np.percentile(residuals_sgd, 5) # 5th percentile (lower error bound)
p95_sgd = np.percentile(residuals_sgd, 95) # 95th percentile (upper error bound)
print(f"5th Percentile of Residuals: {p5_sgd:.4f}")
print(f"95th Percentile of Residuals: {p95_sgd:.4f}")
print('\nMLPRegressor:')
residuals_mlp = y_pred_mlp - y_test # residuals for MLP model
p5_mlp = np.percentile(residuals_mlp, 5)
p95_mlp = np.percentile(residuals_mlp, 95)
print(f"5th Percentile of Residuals: {p5_mlp:.4f}")
print(f"95th Percentile of Residuals: {p95_mlp:.4f}")
# =============================================================================
# 4. Plot Residual Histograms
# =============================================================================
plt.figure(figsize=(14, 6))
# ---- Histogram for SGDRegressor
plt.subplot(1, 2, 1)
plt.hist(residuals_sgd, bins=50, edgecolor='black', alpha=0.7) # histogram
plt.axvline(p5_sgd, color='red', linestyle='--') # 5%
plt.axvline(p95_sgd, color='red', linestyle='--') # 95%
plt.title('Residuals Distribution - SGDRegressor')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.grid(True, linestyle='--')
# ---- Histogram for MLPRegressor
plt.subplot(1, 2, 2)
plt.hist(residuals_mlp, bins=50, edgecolor='black', alpha=0.7)
plt.axvline(p5_mlp, color='red', linestyle='--')
plt.axvline(p95_mlp, color='red', linestyle='--')
plt.title('Residuals Distribution - MLPRegressor')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.grid(True, linestyle='--')
plt.tight_layout()
plt.show()
# =============================================================================
# 5. Mean Squared Error and R² Evaluation
# =============================================================================
sgd_mse = mean_squared_error(y_test, y_pred_sgd) # MSE for SGD model
sgd_r2 = r2_score(y_test, y_pred_sgd) # R² for SGD model
mlp_mse = mean_squared_error(y_test, y_pred_mlp) # MSE for MLP model
mlp_r2 = r2_score(y_test, y_pred_mlp) # R² for MLP model
print(f"SGDRegressor MSE: {sgd_mse:.4f}, R²: {sgd_r2:.4f}")
print(f"MLPRegressor MSE: {mlp_mse:.4f}, R²: {mlp_r2:.4f}")
# =============================================================================
# 6. ShuffleSplit Cross Validation (10 random splits)
# =============================================================================
cv = ShuffleSplit(
n_splits=10, # number of CV splits
test_size=0.1, # 10% test in each split
random_state=123
)
# =============================================================================
# 7. Evaluation Function for Learning Curve + 3-Panel Plot
# =============================================================================
def evaluate_model(model, model_name, X_train, y_train, X_test, y_test, cv):
    """
    Evaluates model performance using:
    - Learning curves
    - Train vs. predicted scatter
    - Test vs. predicted scatter
    - Baseline model comparison
    - Residual vs predicted plot
    """

    # ---- Learning Curve
    train_sizes = np.linspace(0.1, 1.0, 10)  # 10 evenly spaced training sizes

    train_sizes_abs, train_scores, valid_scores = learning_curve(
        estimator=model, X=X_train, y=y_train,
        cv=cv, scoring="r2", train_sizes=train_sizes, n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    valid_mean = valid_scores.mean(axis=1)
    valid_std = valid_scores.std(axis=1)

    # ---- Plot Learning Curve
    plt.figure(figsize=(10, 6))
    plt.title(f"{model_name} Learning Curve")
    plt.xlabel("Training Examples")
    plt.ylabel("R² Score")
    plt.grid(True)

    plt.plot(train_sizes_abs, train_mean, 'o-', color='red', label='Training Score')
    plt.plot(train_sizes_abs, valid_mean, 'o-', color='green', label='Cross-Val Score')

    plt.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std,
                     alpha=0.1, color='red')
    plt.fill_between(train_sizes_abs, valid_mean - valid_std, valid_mean + valid_std,
                     alpha=0.1, color='green')

    plt.legend()
    plt.show()

    # ---- Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)

    # ---- Baseline
    base_pred = np.full_like(y_test, np.mean(y_train))

    # ---- 3-Panel Evaluation
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"{model_name} Performance Evaluation", fontsize=16)

    # Panel 1 — Train
    ax1 = axes[0]
    ax1.scatter(y_train, y_pred_train, alpha=0.6, color='red')
    ax1.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'k--')
    ax1.set_title("Training Data")
    ax1.set_xlabel("Observed y")
    ax1.set_ylabel("Predicted y")
    ax1.grid(True)

    # Panel 2 — Test + Baseline
    ax2 = axes[1]
    ax2.scatter(y_test, y_pred_test, alpha=0.7, color='green')
    ax2.hlines(np.mean(y_train), y_test.min(), y_test.max(),
               colors='blue', linestyles='-.', label="Baseline (Mean)")
    ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
    ax2.set_title("Testing Data")
    ax2.set_xlabel("Observed y")
    ax2.set_ylabel("Predicted y")
    ax2.grid(True)
    ax2.legend()

    # Panel 3 — Residuals
    ax3 = axes[2]
    residuals = y_test - y_pred_test
    ax3.scatter(y_pred_test, residuals, alpha=0.7, color='purple')
    ax3.hlines(0, y_pred_test.min(), y_pred_test.max(), color='red')
    ax3.set_title("Residuals vs Predicted")
    ax3.set_xlabel("Predicted y")
    ax3.set_ylabel("Residuals")
    ax3.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# =============================================================================
# 8. Run Evaluation for Both Models
# =============================================================================
evaluate_model(sgd_model, "SGDRegressor", X_train, y_train, X_test, y_test, cv)
evaluate_model(mlp_model, "MLPRegressor", X_train, y_train, X_test, y_test, cv)
