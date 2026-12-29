
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"
IMAGE_DIR.mkdir(exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(
    BASE_DIR / "data" / "cleaned_energy_data.csv",
    parse_dates=["timestamp"]
)

df = df.set_index("timestamp").sort_index()

sns.set_theme(style="whitegrid")

colors = {
    "solar_generation": "#F59E0B",
    "wind_generation": "#2563EB",
    "renewable_generation": "#059669"
}

def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        IMAGE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

# 1. Monthly renewable energy trends
monthly = df.resample("MS").mean()

plt.figure(figsize=(14, 6))

plt.plot(
    monthly.index,
    monthly["renewable_generation"],
    color="#059669",
    linewidth=2
)

plt.title("Germany - Monthly Renewable Power Generation")
plt.xlabel("Year")
plt.ylabel("Average generation (MW)")
save_chart("01_renewable_energy_trend.png")

# 2. Wind vs solar generation
plt.figure(figsize=(14, 6))

for col in ["solar_generation", "wind_generation"]:
    plt.plot(
        monthly.index,
        monthly[col],
        label=col.replace("_", " ").title(),
        color=colors[col],
        linewidth=2
    )

plt.title("Wind vs Solar Power Generation")
plt.xlabel("Year")
plt.ylabel("Average generation (MW)")
plt.legend()
save_chart("02_wind_vs_solar.png")

# 3. Hourly generation patterns (UTC)
hourly = df.groupby(df.index.hour).mean()

plt.figure(figsize=(12, 6))

for col in ["solar_generation", "wind_generation"]:
    plt.plot(
        hourly.index,
        hourly[col],
        marker="o",
        label=col.replace("_", " ").title(),
        color=colors[col]
    )

plt.title("Average Hourly Renewable Generation")
plt.xlabel("Hour of day (UTC)")
plt.ylabel("Average generation (MW)")
plt.xticks(range(24))
plt.legend()
save_chart("03_hourly_generation.png")

# 4. Seasonal generation patterns
seasonal = df.groupby(df.index.month)[
    ["solar_generation", "wind_generation"]
].mean()

seasonal.plot(
    kind="bar",
    figsize=(12, 6),
    color=["#F59E0B", "#2563EB"]
)

plt.title("Seasonal Renewable Generation Patterns")
plt.xlabel("Month")
plt.ylabel("Average generation (MW)")
plt.xticks(rotation=0)
save_chart("04_seasonal_patterns.png")

# 5. Correlation analysis
plt.figure(figsize=(8, 6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="RdBu_r",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Energy Generation Correlation Matrix")
save_chart("05_correlation_matrix.png")

# 6. Generation distribution
plt.figure(figsize=(12, 6))

sns.histplot(
    df["renewable_generation"].dropna(),
    bins=60,
    kde=True,
    color="#059669"
)

plt.title("Distribution of Renewable Power Generation")
plt.xlabel("Generation (MW)")
plt.ylabel("Frequency")
save_chart("06_generation_distribution.png")

# Save statistical summary
df.describe().to_csv(
    BASE_DIR / "reports" / "statistical_summary.csv"
)

print("\nMissing values:")
print(df.isna().sum())

print("\nStatistical summary:")
print(df.describe())

print("\nCorrelation matrix:")
print(df.corr())

print("\nEDA completed successfully!")
print("Six visualizations saved in the images folder.")