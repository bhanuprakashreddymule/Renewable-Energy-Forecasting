
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load original dataset
df = pd.read_csv(
    BASE_DIR / "data" / "energy_data.csv",
    low_memory=False
)

print("Original dataset shape:", df.shape)

# Select Germany's national renewable energy data
columns = [
    "utc_timestamp",
    "DE_solar_generation_actual",
    "DE_wind_generation_actual"
]

# Extract relevant columns
data = df[columns].copy()

# Rename columns
data.columns = [
    "timestamp",
    "solar_generation",
    "wind_generation"
]

# Convert timestamp
data["timestamp"] = pd.to_datetime(
    data["timestamp"], utc=True
)

# Remove duplicate timestamps and sort
data = data.drop_duplicates(subset="timestamp")
data = data.sort_values("timestamp")

# Maintain hourly frequency
data = data.set_index("timestamp").asfreq("h")

# Identify invalid negative values
for col in ["solar_generation", "wind_generation"]:
    data.loc[data[col] < 0, col] = float("nan")

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())

# Calculate total wind and solar generation
data["renewable_generation"] = (
    data["solar_generation"] +
    data["wind_generation"]
)

# Save processed dataset
data.to_csv(BASE_DIR / "data" / "cleaned_energy_data.csv")

print("\nProcessed dataset shape:", data.shape)

print("\nDataset preview:")
print(data.head(10))

print("\nStatistical summary:")
print(data.describe())

print("\nDate range:")
print(data.index.min(), "to", data.index.max())

print("\nData preprocessing completed successfully!")
