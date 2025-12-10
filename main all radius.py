# ==============================================================
# MULTI-RADIUS ML PIPELINE (RF, SVR, MLP, SGD)
# RF FEATURE IMPORTANCE + DIAGNOSTICS + ENSEMBLE
# All Radii 20 40 60 120 150
# ==============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.linear_model import SGDRegressor

# --------------------------------------------------------------
# METRICS FUNCTION
# --------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    return rmse, mse, mae, mape

# --------------------------------------------------------------
# HYPERPARAMETER GRIDS
# --------------------------------------------------------------
rf_grid = {
    "n_estimators": [200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

svr_grid = {
    "C": [5, 10, 20],
    "epsilon": [0.01, 0.1],
    "gamma": ["scale", 0.01]
}

mlp_grid = {
    "hidden_layer_sizes": [(100, 100)],
    "activation": ["relu", "tanh"],
    "learning_rate_init": [0.001, 0.01]
}

sgd_grid = {
    "alpha": [0.0001, 0.001],
    "learning_rate": ["constant", "adaptive"],
    "eta0": [0.001, 0.01],
    "max_iter": [5000]
}

# --------------------------------------------------------------
# RADIUS LIST
# --------------------------------------------------------------
radius_list = [20, 40, 60, 120, 150]

# Storage dictionary
all_results = {}

# ==============================================================
# MAIN LOOP FOR ALL RADII
# ==============================================================
for R in radius_list:

    print("\n===================================================")
    print(f" RUNNING FULL PIPELINE FOR RADIUS = {R} km")
    print("===================================================\n")

    df = pd.read_csv(f"nmsz_radius_{R}km.csv").dropna()
    df_num = df.select_dtypes(include=["number"])
    
    X = df_num.drop(columns=["Magnitude"]).values
    y = df_num["Magnitude"].values
    feature_names = df_num.drop(columns=["Magnitude"]).columns

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Scaler for SVR, MLP, SGD
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # =============================================
    # 1. RANDOM FOREST
    # =============================================
    rf_search = GridSearchCV(
        RandomForestRegressor(random_state=42),
        rf_grid, cv=5, scoring="neg_mean_squared_error", n_jobs=-1
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_

    y_pred_rf = rf_best.predict(X_test)
    rf_metrics = compute_metrics(y_test, y_pred_rf)

    print(f"RF Metrics (R = {R} km): {rf_metrics}")

    plt.figure(figsize=(8, 6))
    plt.barh(feature_names, rf_best.feature_importances_, color="teal")
    plt.title(f"RF Feature Importance (R = {R} km)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"RF_feature_importance_R{R}.png", dpi=300)
    plt.close()

    # =============================================
    # 2. SVR
    # =============================================
    svr_search = GridSearchCV(
        SVR(kernel="rbf"), svr_grid, cv=5,
        scoring="neg_mean_squared_error", n_jobs=-1
    )
    svr_search.fit(X_train_scaled, y_train)
    svr_best = svr_search.best_estimator_

    y_pred_svr = svr_best.predict(X_test_scaled)
    svr_metrics = compute_metrics(y_test, y_pred_svr)

    print(f"SVR Metrics (R = {R} km): {svr_metrics}")

    # =============================================
    # 3. MLP
    # =============================================
    mlp_search = GridSearchCV(
        MLPRegressor(max_iter=5000, random_state=42),
        mlp_grid, cv=5, scoring="neg_mean_squared_error", n_jobs=-1
    )
    mlp_search.fit(X_train_scaled, y_train)
    mlp_best = mlp_search.best_estimator_

    y_pred_mlp = mlp_best.predict(X_test_scaled)
    mlp_metrics = compute_metrics(y_test, y_pred_mlp)

    print(f"MLP Metrics (R = {R} km): {mlp_metrics}")

    # =============================================
    # 4. SGD
    # =============================================
    sgd_search = GridSearchCV(
        SGDRegressor(loss="squared_error", random_state=0),
        sgd_grid, cv=5, scoring="neg_mean_squared_error", n_jobs=-1
    )
    sgd_search.fit(X_train_scaled, y_train)
    sgd_best = sgd_search.best_estimator_

    y_pred_sgd = sgd_best.predict(X_test_scaled)
    sgd_metrics = compute_metrics(y_test, y_pred_sgd)

    print(f"SGD Metrics (R = {R} km): {sgd_metrics}")

    # =============================================
    # STORE RESULTS FOR THIS RADIUS
    # =============================================
    all_results[R] = {
        "RF": rf_metrics,
        "SVR": svr_metrics,
        "MLP": mlp_metrics,
        "SGD": sgd_metrics
    }

    # ==============================================================
    # PREDICT AT 3 NMSZ CLUSTERS
    # ==============================================================
    cluster_points = {
        "Cluster_A_Reelfoot_Rift":  [36.55, -89.55, 8],
        "Cluster_B_NewMadrid_North": [36.65, -89.45, 12],
        "Cluster_C_Bootheel_Trend":  [36.30, -89.70, 5]
    }

    cluster_results = {}

    for name, coords in cluster_points.items():

        coords_scaled = scaler.transform([coords])

        preds = [
            rf_best.predict([coords])[0],
            svr_best.predict(coords_scaled)[0],
            mlp_best.predict(coords_scaled)[0],
            sgd_best.predict(coords_scaled)[0]
        ]

        cluster_results[name] = {
            "mean": np.mean(preds),
            "min": np.min(preds),
            "max": np.max(preds),
            "preds": preds
        }

    all_results[R]["ENSEMBLE"] = cluster_results

    print(f"\n==== ENSEMBLE RESULTS FOR R = {R} km ====")
    for name, res in cluster_results.items():
        print(f"{name}: Mean={res['mean']:.3f}, Range=({res['min']:.3f}–{res['max']:.3f})")

    # ==============================================================
    # DIAGNOSTIC PLOTS FOR THIS RADIUS
    # ==============================================================

    model_preds = {
        "RF": y_pred_rf,
        "SVR": y_pred_svr,
        "MLP": y_pred_mlp,
        "SGD": y_pred_sgd
    }

    markers = {"RF": "o", "SVR": "s", "MLP": "D", "SGD": "^"}
    colors  = {"RF": "#1f77b4", "SVR": "#ff7f0e", "MLP": "#2ca02c", "SGD": "#d62728"}

    # ----------------------------------------
    # Actual vs Predicted
    # ----------------------------------------
    plt.figure(figsize=(8, 6))
    for model, pred in model_preds.items():
        plt.scatter(y_test, pred, s=60, marker=markers[model],
                    color=colors[model], alpha=0.75, edgecolor="black", linewidth=0.5,
                    label=model)

    plt.xlabel("Actual Magnitude")
    plt.ylabel("Predicted Magnitude")
    plt.title(f"Actual vs Predicted (R = {R} km)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"Actual_vs_Pred_R{R}.png", dpi=300)
    plt.close()

    # ----------------------------------------
    # Residuals vs Predicted
    # ----------------------------------------
    residuals = {
        "RF": y_test - y_pred_rf,
        "SVR": y_test - y_pred_svr,
        "MLP": y_test - y_pred_mlp,
        "SGD": y_test - y_pred_sgd
    }

    plt.figure(figsize=(8, 6))
    for model, res in residuals.items():
        plt.scatter(model_preds[model], res, s=60, marker=markers[model],
                    color=colors[model], alpha=0.75, edgecolor="black",
                    linewidth=0.5, label=model)

    plt.axhline(0, linestyle="--", color="black")
    plt.xlabel("Predicted Magnitude")
    plt.ylabel("Residual (Actual − Predicted)")
    plt.title(f"Residuals vs Predicted (R = {R} km)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"Residuals_R{R}.png", dpi=300)
    plt.close()

    # ----------------------------------------
    # MULTI-PANEL DIAGNOSTIC FRAME
    # ----------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    ax1, ax2, ax3 = axes

    # Panel A — Actual vs Predicted
    for model, pred in model_preds.items():
        ax1.scatter(y_test, pred, s=60, marker=markers[model],
                    color=colors[model], alpha=0.75,
                    edgecolor="black", linewidth=0.5, label=model)
    ax1.set_title(f"(A) Actual vs Predicted — R={R} km")
    ax1.grid(alpha=0.3)
    ax1.legend()

    # Panel B — Residuals
    for model, res in residuals.items():
        ax2.scatter(model_preds[model], res, s=60, marker=markers[model],
                    color=colors[model], alpha=0.75,
                    edgecolor="black", linewidth=0.5)
    ax2.axhline(0, linestyle="--", color="black")
    ax2.set_title(f"(B) Residuals — R={R} km")
    ax2.grid(alpha=0.3)

    # Panel C — Feature Importance
    ax3.barh(feature_names, rf_best.feature_importances_, color="teal")
    ax3.set_title(f"(C) RF Feature Importance — R={R} km")
    ax3.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"Diagnostic_Frame_R{R}.png", dpi=300)
    plt.close()

# END OF LOOP

print("\n\n==============================")
print(" FULL PIPELINE EXECUTED SUCCESSFULLY ")
print("==============================\n")
