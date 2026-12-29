
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import json

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load model metadata
with open(
    BASE_DIR / "models" / "metadata.json"
) as file:
    metadata = json.load(file)

# Load selected model
model = joblib.load(
    BASE_DIR / "models" / "best_model.pkl"
)

print("Selected model:", metadata["best_model"])

# Load machine learning dataset
df = pd.read_csv(
    BASE_DIR / "data" / "ml_dataset.csv",
    parse_dates=["timestamp"]
)

df = df.set_index("timestamp").sort_index()

feature_names = metadata["features"]

X = df[feature_names]

# Separate historical and test observations
test_start = pd.Timestamp(metadata["test_start"])

history = X[
    X.index < test_start - pd.Timedelta(hours=24)
]

test = X[X.index >= test_start]

# Sample observations for SHAP analysis
background = history.sample(
    n=min(500, len(history)),
    random_state=42
)

sample = test.sample(
    n=min(1000, len(test)),
    random_state=42
)

# Explain the selected linear regression model
explainer = shap.LinearExplainer(
    model,
    background
)

shap_values = explainer(sample)

# 1. SHAP summary plot
shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Feature Impact")
plt.tight_layout()

plt.savefig(
    BASE_DIR / "images" / "09_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 2. Global feature importance
importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": np.abs(
        shap_values.values
    ).mean(axis=0)
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    BASE_DIR / "reports" / "feature_importance.csv",
    index=False
)

top_features = importance.head(15)

plt.figure(figsize=(11, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="#059669"
)

plt.gca().invert_yaxis()

plt.title("Global SHAP Feature Importance")
plt.xlabel("Mean absolute SHAP value (MW)")
plt.tight_layout()

plt.savefig(
    BASE_DIR / "images" / "10_feature_importance.png",
    dpi=300
)

plt.close()

# 3. Individual prediction explanation
shap.plots.waterfall(
    shap_values[0],
    max_display=12,
    show=False
)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "images" / "11_prediction_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Display findings
print("\nTOP 10 IMPORTANT FEATURES")
print(importance.head(10).to_string(index=False))

print("\nExplained test observations:", len(sample))

print("\nExplainable AI completed successfully!")
print("Three SHAP visualizations saved.")
