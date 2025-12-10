# ============================================================
# NMSZ EARTHQUAKE ANALYSIS PIPELINE (1970–2025)
# RF + SVR + MLP + SGD + LINEAR REGRESSION 
# ============================================================

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pandas as pd
import numpy as np
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, ShuffleSplit, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import SGDRegressor

# ------------------------------------------------------------
# METRICS FUNCTION
# ------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return rmse, mse, mae, mape

# ============================================================
# LOAD DATA
# ============================================================
df = pd.read_csv("neweq.csv")
df = df.dropna(subset=["latitude", "longitude", "mag"])
# ============================================================
# 1. SEISMICITY MAP
# ============================================================
lats = df["latitude"]; lons = df["longitude"]; mags = df["mag"]
lat_buffer, lon_buffer = 0.6, 0.5
min_lat, max_lat = lats.min()-lat_buffer*0.4, lats.max()+lat_buffer*1.6
min_lon, max_lon = lons.min()-lon_buffer, lons.max()+lon_buffer
marker_sizes = 8 + (mags - mags.min()) * 3.0

plt.figure(figsize=(12, 12))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([min_lon, max_lon, min_lat, max_lat])

ax.add_feature(cfeature.LAND.with_scale('10m'), facecolor="#f2efe9")
ax.add_feature(cfeature.OCEAN.with_scale('10m'), facecolor="#e0f2ff")
ax.add_feature(cfeature.NaturalEarthFeature('physical', 'rivers_lake_centerlines', '10m',
                                            edgecolor="#4C72B0", facecolor='none', linewidth=0.55))
ax.coastlines("10m", linewidth=0.6, color="#444")
ax.add_feature(cfeature.BORDERS.with_scale("10m"), linestyle="--", linewidth=0.5)
ax.add_feature(cfeature.STATES.with_scale("10m"), linewidth=0.4)

sc = ax.scatter(lons, lats, s=marker_sizes, c=mags, cmap="viridis_r", alpha=0.85,
                edgecolor="black", linewidth=0.25, transform=ccrs.PlateCarree())
cbar = plt.colorbar(sc, shrink=0.65); cbar.set_label("Magnitude (Mw)", fontsize=12)

gl = ax.gridlines(draw_labels=True, linewidth=0.4, linestyle="--", alpha=0.35)
gl.top_labels = False; gl.right_labels = False

plt.title("Seismicity of the NMSZ (1970–2025)", fontsize=17)
plt.savefig("Seismicity_Map.png", dpi=600, bbox_inches="tight")
plt.show()

# ============================================================
# 2. TIME SERIES
# ============================================================
df["time"] = pd.to_datetime(df["time"], errors="coerce")
df = df.dropna(subset=["time"]).sort_values("time")
df["mag_smooth"] = df["mag"].rolling(window=30, center=True).mean()

plt.figure(figsize=(12, 6))
plt.plot(df["time"], df["mag"], alpha=0.7, label="Magnitude")
plt.plot(df["time"], df["mag_smooth"], linewidth=2, label="30-event rolling mean")

max_idx = df["mag"].idxmax()
plt.scatter(df.loc[max_idx, "time"], df.loc[max_idx, "mag"], color="red", s=80, zorder=3,
            label=f"Max Mw={df.loc[max_idx,'mag']:.1f}")

plt.title("Magnitude Through Time (1970–2025)")
plt.ylabel("Magnitude (Mw)")
plt.legend()
plt.savefig("Magnitude_Timeseries.png", dpi=600, bbox_inches="tight")
plt.show()

# ============================================================
# 3. PAIRPLOT
# ============================================================
pair_df = df[["mag", "depth", "latitude", "longitude", "nst", "rms"]].dropna()
sns.pairplot(pair_df, diag_kind="kde")
plt.savefig("Pairplot.png", dpi=400, bbox_inches="tight")
plt.show()

# ============================================================
# 4. MAGNITUDE DISTRIBUTION
# ============================================================
plt.figure(figsize=(10, 5))
sns.histplot(df["mag"], bins=30, kde=True, alpha=0.75)
plt.xlabel("Magnitude (Mw)")
plt.title("Magnitude Distribution (1970–2025)")
plt.savefig("Magnitude_Distribution.png", dpi=400, bbox_inches="tight")
plt.show()

# ============================================================
# 5. CORRELATION HEATMAP
# ============================================================
plt.figure(figsize=(7, 6))
sns.heatmap(pair_df.corr(), annot=True, cmap="RdBu_r", center=0)
plt.title("Correlation Heatmap of Earthquake Parameters")
plt.savefig("Correlation_Heatmap.png", dpi=400, bbox_inches="tight")
plt.show()

# ============================================================
# PREPARE DATA FOR ML MODELS
# ============================================================
ml_df = df[["latitude", "longitude", "depth", "nst", "rms", "mag"]].dropna()
X = ml_df[["latitude", "longitude", "depth", "nst", "rms"]].values
y = ml_df["mag"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

 #Save
np.save('X_train.npy', X_train)
np.save('X_test.npy', X_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)
print("\n Train-test split saved successfully!")



