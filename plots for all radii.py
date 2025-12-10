# -*- coding: utf-8 -*-
"""
Final High-Readability Visualization Suite
Keeping Only:
1. Model Error Heatmap
3. Ridgeline KDE Distribution
5. Error Violin + Strip Plot
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# ------------------------------------------------------------------
# GLOBAL STYLE
# ------------------------------------------------------------------
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 180
plt.rcParams["axes.titlesize"] = 18
plt.rcParams["axes.labelsize"] = 16
plt.rcParams["xtick.labelsize"] = 14
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["legend.fontsize"] = 14

# Load data
df = pd.read_csv("NMSZ_Cluster_Predictions.csv")
models = ["RF", "SVR", "MLP", "SGD"]

# ================================================================
# 1️⃣ MODEL ERROR HEATMAP (Refined)
# ================================================================

df_err = df.copy()
for m in models:
    df_err[m] = df_err[m] - df_err["Real_Magnitude"]

heat_err = df_err.pivot_table(
    index="Cluster", columns="Radius", values=models
)

plt.figure(figsize=(12, 6))
sns.heatmap(
    heat_err, annot=True, fmt=".2f",
    cmap="coolwarm", center=0,
    linewidths=1.8, linecolor="white",
    annot_kws={"size": 12},
    cbar_kws={"label": "Prediction Error (Model - Actual)"}
)
plt.title("Model Error Across Radii and Clusters", pad=14)
plt.tight_layout()
plt.show()


# ================================================================
# 3️⃣ STACKED KDE RIDGELINE (Refined)
# ================================================================

plt.figure(figsize=(10, 8))
radii = sorted(df["Radius"].unique())
offset = 0.5

for i, R in enumerate(radii):
    sub = df[df["Radius"] == R]
    preds = sub[models].values.flatten()

    kde = gaussian_kde(preds)
    xs = np.linspace(preds.min(), preds.max(), 300)
    ys = kde(xs)

    ys_scaled = ys / ys.max() * 0.45  # Normalization for readability

    plt.fill_between(xs, ys_scaled + i*offset,
                     i*offset, alpha=0.75, linewidth=1)

    plt.text(xs.min() - 0.10, i*offset,
             f"{R} km", fontsize=14, va="center")

plt.title("Distribution of Model Predictions Across Radii", pad=15)
plt.xlabel("Predicted Magnitude")
plt.ylabel("Stacked KDE Layers")
plt.tight_layout()
plt.show()


# ================================================================
# 5️⃣ ERROR VIOLIN + STRIP PLOT (Refined)
# ================================================================

df_long = df.melt(
    id_vars=["Radius","Cluster","Real_Magnitude"],
    value_vars=models,
    var_name="Model", value_name="Predicted"
)
df_long["Error"] = df_long["Predicted"] - df_long["Real_Magnitude"]

plt.figure(figsize=(10, 6))
sns.violinplot(
    data=df_long, x="Model", y="Error",
    inner="quartile", palette="husl",
    cut=0, linewidth=1.6
)
sns.stripplot(
    data=df_long, x="Model", y="Error",
    color="black", size=4, alpha=0.55
)

plt.axhline(0, color="red", linestyle="--", linewidth=2)
plt.title("Prediction Error Distribution by Model", pad=12)
plt.ylabel("Prediction Error (Model - Actual)")
plt.tight_layout()
plt.show()

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------------
df = pd.read_csv("NMSZ_Cluster_Predictions.csv")

# Extract for ALL clusters combined: take mean magnitude per radius
df_mean = df.groupby("Radius")[["RF","MLP","SVR","SGD","Real_Magnitude"]].mean().reset_index()

# ------------------------------------------------------------------
# PLOT STYLE
# ------------------------------------------------------------------
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 180
plt.rcParams["axes.titlesize"] = 20
plt.rcParams["axes.labelsize"] = 16
plt.rcParams["xtick.labelsize"] = 14
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["legend.fontsize"] = 14

# Colors matching your example figure
colors = {
    "RF": "#1f77b4",      # blue
    "MLP": "#d62728",     # red
    "SVR": "#2ca02c",     # green
    "SGD": "#9467bd"      # purple
}

# ------------------------------------------------------------------
# LINE PLOT
# ------------------------------------------------------------------
plt.figure(figsize=(12,6))

plt.plot(df_mean["Radius"], df_mean["RF"], marker="o", linewidth=2.5,
         color=colors["RF"], label="RF")
plt.plot(df_mean["Radius"], df_mean["MLP"], marker="s", linewidth=2.5,
         color=colors["MLP"], label="MLP")
plt.plot(df_mean["Radius"], df_mean["SVR"], marker="^", linewidth=2.5,
         color=colors["SVR"], label="SVR")
plt.plot(df_mean["Radius"], df_mean["SGD"], marker="D", linewidth=2.5,
         color=colors["SGD"], label="SGD")

# Observed magnitude (dashed)
obs = df_mean["Real_Magnitude"].iloc[0]
plt.axhline(
    y=obs, linestyle="--", linewidth=2, color="black",
    label="Observed Magnitude"
)

# ------------------------------------------------------------------
# LABELING
# ------------------------------------------------------------------
plt.title("Model Performance Across Spatial Radii", pad=12)
plt.xlabel("Radius (km)")
plt.ylabel("Predicted Magnitude")
plt.legend(title="Models", loc="center left", bbox_to_anchor=(1, 0.5))
plt.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.show()
import numpy as np 
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import rcParams
from matplotlib.patches import Patch

# ---------- Premium Style Enhancements ----------
rcParams['font.size'] = 12
rcParams['axes.labelsize'] = 16
rcParams['axes.titlesize'] = 18
rcParams['xtick.labelsize'] = 12

# -------------------------------------------------------
# MODELS
# -------------------------------------------------------
models = ["RF", "SVR", "MLP", "SGD"]

# -------------------------------------------------------
# RADII (km)
# -------------------------------------------------------
radii = [20, 40, 60, 120, 150]

# -------------------------------------------------------
# MODEL PERFORMANCE — EXACT VALUES FROM YOUR TABLE
# -------------------------------------------------------
rmse = np.array([
    [0.296, 0.289, 0.308, 0.285],   # 20 km
    [0.368, 0.376, 0.368, 0.373],   # 40 km
    [0.372, 0.384, 0.367, 0.371],   # 60 km
    [0.387, 0.391, 0.383, 0.386],   # 120 km
    [0.335, 0.352, 0.339, 0.343]    # 150 km
])

mse = np.array([
    [0.0877, 0.0834, 0.0948, 0.0811],
    [0.1357, 0.1411, 0.1356, 0.1394],
    [0.1387, 0.1475, 0.1348, 0.1377],
    [0.1500, 0.1526, 0.1468, 0.1491],
    [0.1119, 0.1238, 0.1147, 0.1177]
])

mae = np.array([
    [0.227, 0.203, 0.237, 0.218],
    [0.257, 0.245, 0.254, 0.264],
    [0.269, 0.258, 0.261, 0.268],
    [0.269, 0.248, 0.261, 0.268],
    [0.249, 0.244, 0.253, 0.257]
])

mape = np.array([
    [9.66, 8.36, 10.17, 9.31],
    [10.45, 9.58, 10.24, 10.74],
    [10.80, 9.97, 10.42, 10.78],
    [10.77, 9.53, 10.36, 10.75],
    [10.10, 9.51, 10.31, 10.51]
])

# -------------------------------------------------------
# COLOR GRADIENTS
# -------------------------------------------------------
c_r = plt.cm.cool(np.linspace(0.2, 0.8, len(models)))     
c_m = plt.cm.inferno(np.linspace(0.3, 0.9, len(models)))  
c_a = plt.cm.cividis(np.linspace(0.3, 0.9, len(models)))  
c_p = plt.cm.plasma(np.linspace(0.2, 0.8, len(models)))   

metric_gradients = [c_r, c_m, c_a]   # RMSE, MSE, MAE
mape_colors      = c_p               # MAPE

# -------------------------------------------------------
# FIGURE SETUP
# -------------------------------------------------------
fig = plt.figure(figsize=(18, 8))

# =======================================================
# 3D BAR PLOT — RMSE, MSE, MAE 
# =======================================================
ax = fig.add_subplot(121, projection='3d')

metrics = ["RMSE", "MSE", "MAE"]
metric_values = [rmse.mean(axis=0), mse.mean(axis=0), mae.mean(axis=0)]

xpos = np.arange(len(models))
ypos = np.arange(len(metrics))

xM, yM = np.meshgrid(xpos, ypos)
xM = xM.flatten()
yM = yM.flatten()
zpos = np.zeros_like(xM)

dx = dy = 0.45

gradient_colors = []
for mi, g in enumerate(metric_gradients):
    for j in range(len(models)):
        glossy = g[j] * 0.85 + np.array([1, 1, 1, 1]) * 0.12
        gradient_colors.append(glossy)

dz = np.array(metric_values).flatten()

ax.bar3d(
    xM, yM, zpos,
    dx, dy, dz,
    color=gradient_colors,
    alpha=0.95,
    shade=True
)

ax.set_xticks(xpos + dx / 2)
ax.set_xticklabels(models, fontweight='bold')
ax.set_yticks(ypos + dy / 2)
ax.set_yticklabels(metrics, fontweight='bold')
ax.set_zlabel("Error", fontweight='bold')
ax.set_title("Model Comparison (RMSE · MSE · MAE)", pad=20)
ax.view_init(elev=25, azim=-55)

legend_patches = [
    Patch(facecolor=c_r[2], label="RMSE"),
    Patch(facecolor=c_m[2], label="MSE"),
    Patch(facecolor=c_a[2], label="MAE")
]
ax.legend(handles=legend_patches, fontsize=12)

# =======================================================
# 3D BAR PLOT — MAPE 
# =======================================================
ax2 = fig.add_subplot(122, projection='3d')

x = np.arange(len(models))
y = np.zeros_like(x)
z = np.zeros_like(x)

dz2 = mape.mean(axis=0)

glow_colors = []
for col in mape_colors:
    glow = col * 0.85 + np.array([1, 1, 1, 1]) * 0.12
    glow_colors.append(glow)

ax2.bar3d(
    x, y, z,
    dx, dy, dz2,
    color=glow_colors,
    alpha=0.95,
    shade=True
)

ax2.set_xticks(x + dx / 2)
ax2.set_xticklabels(models, fontweight='bold')
ax2.set_yticks([])
ax2.set_zlabel("MAPE (%)", fontweight='bold')
ax2.set_title("Model Comparison (MAPE)", pad=20)
ax2.view_init(elev=25, azim=-55)

legend_patches2 = [Patch(facecolor=glow_colors[2], label="MAPE")]
ax2.legend(handles=legend_patches2, fontsize=12)

plt.tight_layout()
plt.show()
