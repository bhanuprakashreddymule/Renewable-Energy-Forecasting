
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load cleaned dataset
df = pd.read_csv(
    BASE_DIR / "data" / "cleaned_energy_data.csv",
    parse_dates=["timestamp"]
)

df = df.set_index("timestamp").sort_index()
df = df.asfreq("h")

target = "renewable_generation"

# Forecast horizon: 24 hours
HORIZON = 24

features = pd.DataFrame(index=df.index)

# Calendar features for the forecasted hour
features["hour"] = df.index.hour
features["day_of_week"] = df.index.dayofweek
features["month"] = df.index.month
features["day_of_year"] = df.index.dayofyear
features["is_weekend"] = (
    df.index.dayofweek >= 5
).astype(int)

# Cyclical time features
features["hour_sin"] = np.sin(
    2 * np.pi * features["hour"] / 24
)

features["hour_cos"] = np.cos(
    2 * np.pi * features["hour"] / 24
)

features["month_sin"] = np.sin(
    2 * np.pi * (features["month"] - 1) / 12
)

features["month_cos"] = np.cos(
    2 * np.pi * (features["month"] - 1) / 12
)

# Historical generation features
for lag in [24, 25, 48, 72, 168]:
    features[f"lag_{lag}"] = df[target].shift(lag)

# Historical wind and solar features
features["solar_lag_24"] = (
    df["solar_generation"].shift(HORIZON)
)

features["wind_lag_24"] = (
    df["wind_generation"].shift(HORIZON)
)

# Rolling statistics using available history
history = df[target].shift(HORIZON)

for window in [24, 72, 168]:

    features[f"rolling_mean_{window}"] = (
        history.rolling(window).mean()
    )

    features[f"rolling_std_{window}"] = (
        history.rolling(window).std()
    )

# Add prediction target
features[target] = df[target]

# Remove rows with unavailable features or targets
original_rows = len(features)

features = features.dropna()

# Save machine learning dataset
features.to_csv(
    BASE_DIR / "data" / "ml_dataset.csv"
)

# Display results
print("\nFeature engineering completed!")

print("\nOriginal rows:", original_rows)
print("Usable rows:", len(features))
print("Removed rows:", original_rows - len(features))
print("Total features:", len(features.columns) - 1)

print("\nFeature names:")
print(features.columns.tolist())

print("\nDataset preview:")
print(features.head())

print("\nMissing values:")
print(features.isna().sum().sum())

print("\nForecast horizon: 24 hours")
print("Machine learning dataset saved successfully!")
